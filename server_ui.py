import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image, ImageDraw
import io
import base64
import uvicorn
import os
import shutil
import glob

app = FastAPI(title="Silica PUF Verifier", description="Unlimited Gallery Mode")

# --- CONFIGURATION ---
REF_STORAGE_DIR = "puf_reference_library"
os.makedirs(REF_STORAGE_DIR, exist_ok=True)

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
    h_matrix_loose, mask_loose = cv2.findHomography(points2, points1, cv2.RANSAC, 8.0)
    score_loose = np.sum(mask_loose) if h_matrix_loose is not None else 0
    
    gain_ratio = score_loose / score_strict if score_strict > 0 else 0
    
    if gain_ratio > 2.0: 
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
    if img is None: return None
    warped = perspective_correction_macro(img)
    if warped is None: return None # Strict pipeline
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    return clahe.apply(warped)

# --- ORIGINAL FILE UPLOAD ENDPOINT (Legacy) ---
@app.post("/register/{puf_id}")
async def register_puf(puf_id: str, file: UploadFile = File(...)):
    print(f"--- REGISTER REQUEST: {puf_id} ---", flush=True)
    image_bytes = await file.read()
    processed_img = preprocess_pipeline(image_bytes)
    if processed_img is None:
        return JSONResponse(status_code=400, content={"status": "Error", "detail": "Marker not found"})
    existing_files = glob.glob(os.path.join(REF_STORAGE_DIR, f"{puf_id}_*.png"))
    new_index = len(existing_files)
    save_path = os.path.join(REF_STORAGE_DIR, f"{puf_id}_{new_index}.png")
    cv2.imwrite(save_path, processed_img)
    print(f"✅ Enrolled {puf_id} as Image #{new_index}", flush=True)
    return {"status": "Registered", "total_images": new_index + 1}

# ==========================================
# --- UI INTEGRATION ENDPOINTS (BASE44) ---
# ==========================================

# 1. ENROLLMENT ENDPOINT FOR UI
class RegisterRequest(BaseModel):
    product_id: str
    image_data: str  # Base64 string

@app.post("/register_ui")
async def register_ui_base64(payload: RegisterRequest):
    print(f"--- UI REGISTER REQUEST: {payload.product_id} ---", flush=True)
    try:
        # Decode Base64
        b64_string = payload.image_data
        if "," in b64_string:
            b64_string = b64_string.split(",")[1]
        image_bytes = base64.b64decode(b64_string)

        # Process
        processed_img = preprocess_pipeline(image_bytes)
        if processed_img is None:
             return {"status": "ERROR", "message": "Could not detect tag boundaries. Try moving closer."}

        # Save to Gallery
        existing_files = glob.glob(os.path.join(REF_STORAGE_DIR, f"{payload.product_id}_*.png"))
        new_index = len(existing_files)
        save_path = os.path.join(REF_STORAGE_DIR, f"{payload.product_id}_{new_index}.png")
        cv2.imwrite(save_path, processed_img)
        
        print(f"✅ UI Enrolled {payload.product_id} (Image #{new_index})")
        return {"status": "SUCCESS", "message": f"Successfully enrolled image #{new_index + 1}"}
    except Exception as e:
        print(f"❌ Error: {e}")
        return {"status": "ERROR", "message": str(e)}

# 2. VERIFICATION ENDPOINT FOR UI
class VerifyRequest(BaseModel):
    product_id: str
    image_data: str

@app.post("/verify_ui")
async def verify_ui_base64(payload: VerifyRequest):
    print(f"--- UI VERIFY REQUEST: {payload.product_id} ---", flush=True)
    try:
        b64_string = payload.image_data
        if "," in b64_string:
            b64_string = b64_string.split(",")[1]
        image_bytes = base64.b64decode(b64_string)

        scan_img = preprocess_pipeline(image_bytes)
        if scan_img is None:
             return {"result": "ERROR", "message": "Could not detect tag boundaries."}

        best_inliers = 0
        reference_files = glob.glob(os.path.join(REF_STORAGE_DIR, f"{payload.product_id}_*.png"))
        
        if not reference_files:
             return {"result": "UNKNOWN", "message": "Product ID not found.", "confidence": "0%"}

        print(f"🔍 Comparing against {len(reference_files)} images...", flush=True)
        for ref_path in reference_files:
            reference_img = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
            inliers, _, _ = align_images_homography(reference_img, scan_img)
            if inliers > best_inliers: best_inliers = inliers

        if best_inliers >= MIN_INLIERS_FOR_MATCH:
            verdict = "AUTHENTIC"
            confidence = min(100, (best_inliers / 50.0) * 100)
            is_genuine = True
        else:
            verdict = "COUNTERFEIT"
            confidence = (best_inliers / 50.0) * 100
            is_genuine = False

        print(f"✅ UI MATCH: {best_inliers} inliers -> {verdict}")
        return {
            "result": verdict,
            "confidence": f"{confidence:.1f}%",
            "matches": best_inliers,
            "is_genuine": is_genuine
        }
    except Exception as e:
        return {"result": "ERROR", "message": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)