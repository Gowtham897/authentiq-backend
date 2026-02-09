import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, ImageDraw
import io
import base64
import uvicorn
import os
import shutil  # Added for file management

app = FastAPI(title="Silica PUF Verifier", description="Multi-Reference Gallery Mode")

# --- CONFIGURATION ---
REF_STORAGE_DIR = "puf_reference_library"
os.makedirs(REF_STORAGE_DIR, exist_ok=True)
MAX_REFERENCES = 3  # We keep the last 3 enrollments for each tag

# --- TUNING ---
MIN_INLIERS_FOR_MATCH = 50 
UNCERTAIN_THRESHOLD = 20
BLUR_THRESHOLD = 40.0 

# --- CORE IMAGE PROCESSING ---

def align_images_homography(reference_img, sample_img, max_features=5000):
    orb = cv2.ORB_create(max_features)
    kp1, desc1 = orb.detectAndCompute(reference_img, None)
    kp2, desc2 = orb.detectAndCompute(sample_img, None)
    
    if desc1 is None or desc2 is None: return 0, None, None

    matcher = cv2.DescriptorMatcher_create(cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING)
    matches = matcher.match(desc1, desc2, None)
    matches = list(matches)
    matches.sort(key=lambda x: x.distance, reverse=False)

    pool_size = max(100, int(len(matches) * 0.30))
    match_pool = matches[:pool_size]

    if len(match_pool) < 4: return 0, None, None

    points1 = np.float32([kp1[m.queryIdx].pt for m in match_pool])
    points2 = np.float32([kp2[m.trainIdx].pt for m in match_pool])

    # --- PASS 1: STRICT CHECK (RANSAC 5.0) ---
    h_matrix_strict, mask_strict = cv2.findHomography(points2, points1, cv2.RANSAC, 5.0)
    score_strict = np.sum(mask_strict) if h_matrix_strict is not None else 0

    if score_strict >= MIN_INLIERS_FOR_MATCH:
        return score_strict, h_matrix_strict, match_pool
        
    if score_strict < 10:
        return score_strict, h_matrix_strict, match_pool

    # --- PASS 2: RECOVERY CHECK (RANSAC 8.0) ---
    # print(f"    ...attempting recovery on partial score {score_strict}...", flush=True)
    h_matrix_loose, mask_loose = cv2.findHomography(points2, points1, cv2.RANSAC, 8.0)
    score_loose = np.sum(mask_loose) if h_matrix_loose is not None else 0
    
    gain_ratio = score_loose / score_strict if score_strict > 0 else 0
    
    if gain_ratio > 2.0: 
         # print(f"    ...recovery successful ({score_strict} -> {score_loose})", flush=True)
         return score_loose, h_matrix_loose, match_pool
    else:
         return score_strict, h_matrix_strict, match_pool

def perspective_correction_macro(img):
    try:
        blurred = cv2.GaussianBlur(img, (9, 9), 0)
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, 11, 2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return None 
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        display_cnt = None
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 2000: continue 
            approx = cv2.approxPolyDP(cnt, 0.05 * cv2.arcLength(cnt, True), True)
            if len(approx) == 4:
                display_cnt = approx
                break
        if display_cnt is None: return None
        pts = display_cnt.reshape(4, 2)
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)] 
        rect[2] = pts[np.argmax(s)] 
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)] 
        rect[3] = pts[np.argmax(diff)] 
        dst = np.array([[0, 0], [512, 0], [512, 512], [0, 512]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(img, M, (512, 512))
    except: return None

def preprocess_pipeline(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    warped = perspective_correction_macro(img)
    if warped is None: return None
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    return clahe.apply(warped)

def generate_visual_identicon(img_array):
    h, w = img_array.shape
    center_crop = img_array[h//2-20:h//2+20, w//2-20:w//2+20]
    avg_color = int(np.mean(center_crop))
    img = Image.new('RGB', (300, 300), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 100, 200, 200], fill=(50, avg_color, 150))
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffered.getvalue()).decode()}"

# --- ENDPOINTS ---

@app.post("/register/{puf_id}")
async def register_puf(puf_id: str, file: UploadFile = File(...)):
    print(f"--- REGISTER REQUEST: {puf_id} ---", flush=True)
    image_bytes = await file.read()
    processed_img = preprocess_pipeline(image_bytes)
    
    if processed_img is None:
        return JSONResponse(status_code=400, content={"status": "Error", "detail": "Marker not found"})

    # --- GALLERY LOGIC: CIRCULAR BUFFER ---
    # 1. Check which slots exist
    slots = []
    for i in range(MAX_REFERENCES):
        if os.path.exists(os.path.join(REF_STORAGE_DIR, f"{puf_id}_{i}.png")):
            slots.append(i)
    
    target_slot = 0
    if len(slots) < MAX_REFERENCES:
        # Fill next empty slot
        target_slot = len(slots)
    else:
        # Buffer full: Shift 1->0, 2->1, New->2
        print(f"ℹ️ Gallery full. Overwriting oldest...", flush=True)
        for i in range(MAX_REFERENCES - 1):
            src = os.path.join(REF_STORAGE_DIR, f"{puf_id}_{i+1}.png")
            dst = os.path.join(REF_STORAGE_DIR, f"{puf_id}_{i}.png")
            if os.path.exists(src):
                shutil.move(src, dst)
        target_slot = MAX_REFERENCES - 1

    save_path = os.path.join(REF_STORAGE_DIR, f"{puf_id}_{target_slot}.png")
    cv2.imwrite(save_path, processed_img)
    
    print(f"✅ Enrolled {puf_id} (Slot {target_slot + 1}/{MAX_REFERENCES})", flush=True)
    return {"status": "Registered", "slot": target_slot, "visual_id": generate_visual_identicon(processed_img)}

@app.post("/verify/{puf_id}")
async def verify_puf(puf_id: str, file: UploadFile = File(...)):
    print("--- VERIFY REQUEST ---", flush=True)
    
    # 1. Load Scan
    image_bytes = await file.read()
    scan_img = preprocess_pipeline(image_bytes)
    if scan_img is None:
         return {"verdict": "BLURRY", "confidence_score": "0.0%", "hamming_distance": "No Marker", "visual_comparison": { "scanned_identicon": None }}

    # 2. Check Blur
    blur_score = cv2.Laplacian(scan_img, cv2.CV_64F).var()
    if blur_score < BLUR_THRESHOLD:
        print(f"⚠️ BLURRY IMAGE DETECTED (Score: {blur_score:.1f})", flush=True)
        return {"verdict": "RETRY - BLURRY", "confidence_score": "0.0%", "hamming_distance": "Blurry", "visual_comparison": { "scanned_identicon": None }}

    # 3. GALLERY MATCHING
    best_inliers = 0
    
    # Loop through all stored references (0, 1, 2)
    for i in range(MAX_REFERENCES):
        ref_path = os.path.join(REF_STORAGE_DIR, f"{puf_id}_{i}.png")
        if not os.path.exists(ref_path): continue
        
        reference_img = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
        inliers, _, _ = align_images_homography(reference_img, scan_img)
        
        if inliers > best_inliers:
            best_inliers = inliers

    # 4. Verdict
    if best_inliers >= MIN_INLIERS_FOR_MATCH:
        verdict = "AUTHENTIC"
        confidence = min(100, (best_inliers / 50.0) * 100)
    elif best_inliers >= UNCERTAIN_THRESHOLD:
        verdict = "UNCERTAIN - RETRY" 
        confidence = (best_inliers / 50.0) * 100
    else:
        verdict = "COUNTERFEIT"
        confidence = 0.0

    print(f"✅ MATCHES (Best of {MAX_REFERENCES}): {best_inliers} (Needs {MIN_INLIERS_FOR_MATCH}) -> {verdict}", flush=True)

    return {
        "verdict": verdict,
        "confidence_score": f"{confidence:.1f}%",
        "hamming_distance": f"Inliers: {best_inliers}",
        "visual_comparison": { "scanned_identicon": generate_visual_identicon(scan_img) }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)