# Start the FastAPI server if run as main

#!/usr/bin/env python3
"""
Enhanced SAM2 Video Annotation Server
Integrates server.py functionality with segDrawer2.html interface
Supports magic tool, rectangular tool, and pencil drawing tool
"""

from fastapi import FastAPI, status, File, Form, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, StreamingResponse
from starlette.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware

# Add SAM2 path to Python path
import sys
sys.path.append('/home/arvinds7/Desktop/ML3/sam2')


# --- SAM1 imports ---
from segment_anything.build_sam import sam_model_registry
from segment_anything.predictor import SamPredictor
# --- SAM2 imports ---
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

import os
import cv2
import time
import torch
import shutil
import zipfile
import tempfile
import numpy as np
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from base64 import b64encode, b64decode
from typing import List, Optional
import uvicorn
import random
import warnings

# Silence noisy SAM2 C-extension warning; SAM2 falls back gracefully without post-processing
warnings.filterwarnings(
    "ignore",
    message=r".*cannot import name '_C' from 'sam2'.*",
    category=UserWarning,
)

class EnhancedAnnotationServer:
    def setup_routes(self):
        # --- Add postprocessing endpoint from server 5.py ---
        @self.app.post("/postprocess")
        async def postprocess_images(
            mask_image: UploadFile = File(...),
            image_name: str = Form("image")
        ):
            """Process mask for postprocessing"""
            try:
                mask_data = await mask_image.read()
                result_image = process_combined_mask_server(mask_data)
                # Convert result to base64
                result_pil = Image.fromarray(result_image)
                result_base64 = self.pil_image_to_base64(result_pil)
                return JSONResponse({
                    "result": result_base64,
                    "message": "Postprocessing completed"
                })
            except Exception as e:
                print(f"Error in postprocessing: {e}")
                return JSONResponse({"error": str(e)}, status_code=500)

        # --- Add save_masks endpoint from server 5.py (already present, keep latest logic) ---
        # --- Add download_annotated_image endpoint from server 5.py (already present, keep latest logic) ---

        # --- Add everything endpoint from server 5.py if not present ---
        @self.app.post("/everything")
        async def seg_everything():
            """Handle automatic segmentation"""
            try:
                if self.mask_generator and self.GLOBAL_IMAGE is not None:
                    masks = self.mask_generator.generate(self.GLOBAL_IMAGE)
                    # Create combined mask image
                    if masks:
                        h, w = self.GLOBAL_IMAGE.shape[:2]
                        combined_mask = np.zeros((h, w), dtype=np.uint8)
                        for i, mask_data in enumerate(masks):
                            mask = mask_data['segmentation']
                            combined_mask[mask] = (i % 254) + 1
                        mask_pil = Image.fromarray(combined_mask)
                        mask_base64 = self.pil_image_to_base64(mask_pil)
                        return JSONResponse({
                            "mask": mask_base64,
                            "num_masks": len(masks)
                        })
                return JSONResponse({"error": "No mask generator available"}, status_code=500)
            except Exception as e:
                print(f"Error in seg_everything: {e}")
                return JSONResponse({"error": str(e)}, status_code=500)

        # --- Add undo endpoint from server 5.py ---
        @self.app.post("/undo")
        async def undo_mask():
            """Undo last mask operation"""
            try:
                if self.interactive_mask:
                    self.interactive_mask.pop()
                if self.segmented_mask:
                    self.segmented_mask.pop()
                return JSONResponse({"message": "Undo successful"})
            except Exception as e:
                return JSONResponse({"error": str(e)}, status_code=500)

        @self.app.post("/batch_images")
        async def process_batch_images(folder_path: str = Form(...)):
            """Process a folder of images for annotation using SAM1 (batch mode)"""
            import gc
            supported_exts = ['.jpg', '.jpeg', '.png']
            image_files = [f for f in os.listdir(folder_path) if os.path.splitext(f)[1].lower() in supported_exts]
            image_files.sort()
            results = []
            max_dim = 512
            for fname in image_files:
                try:
                    img_path = os.path.join(folder_path, fname)
                    img = np.array(Image.open(img_path))
                    h, w = img.shape[:2]
                    if h > max_dim or w > max_dim:
                        scale = max_dim / max(h, w)
                        new_h, new_w = int(h * scale), int(w * scale)
                        img = cv2.resize(img, (new_w, new_h))
                    img = img[:,:,:-1] if img.shape[2] == 4 else img[:,:,:3]
                    self.sam1_predictor.set_image(img)
                    # Optionally, run a dummy prediction to warm up (or let frontend send clicks)
                    # masks_, scores, logits = self.sam1_predictor.predict(...)
                    results.append({"filename": fname, "shape": img.shape})
                    # Release memory
                    del img
                    gc.collect()
                except Exception as e:
                    results.append({"filename": fname, "error": str(e)})
            return JSONResponse({"message": f"Processed {len(results)} images.", "results": results}, status_code=200)
        # ...existing code...

        # Track current image index for folder annotation
        self.current_image_index = 0

        @self.app.post("/set_current_image_index")
        async def set_current_image_index(request: Request):
            """Set the current image index from frontend when navigating images in a folder"""
            try:
                data = await request.json()
                idx = int(data.get("index", 0))
                self.current_image_index = idx
                print(f"[DEBUG] Set current image index to {idx}")
                return JSONResponse({"message": "Current image index set."}, status_code=200)
            except Exception as e:
                print(f"Error setting current image index: {e}")
                return JSONResponse({"error": str(e)}, status_code=400)

        @self.app.get("/download_annotated_image")
        async def download_annotated_image():
            """Download backend-generated annotated image using backend masks"""
            try:
                # Use the global image as base
                if self.GLOBAL_IMAGE is None:
                    return JSONResponse({"error": "No base image available."}, status_code=400)

                base_img = self.GLOBAL_IMAGE.copy()
                if isinstance(base_img, Image.Image):
                    base_img = np.array(base_img)

                # Get original image size if available, otherwise use current size
                if hasattr(self, 'ORIGINAL_SIZE') and self.ORIGINAL_SIZE:
                    orig_h, orig_w = self.ORIGINAL_SIZE
                    # Resize base image back to original size if needed
                    if base_img.shape[:2] != (orig_h, orig_w):
                        base_img = cv2.resize(base_img, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                        print(f"[DEBUG] Resized base image from {self.GLOBAL_IMAGE.shape[:2]} to {(orig_h, orig_w)}")
                    h, w = orig_h, orig_w
                else:
                    h, w = base_img.shape[:2]

                lane_mask = np.zeros((h, w), dtype=np.uint8)
                drivable_mask = np.zeros((h, w), dtype=np.uint8)

                # Use backend masks instead of reconstructing from frontend pixel indices
                if hasattr(self, 'interactive_mask') and self.interactive_mask:
                    print(f"[DEBUG] Using {len(self.interactive_mask)} backend masks for download")

                    for mask_data in self.interactive_mask:
                        mask = mask_data['mask']
                        label = mask_data['label']

                        # Resize mask to match target dimensions if needed
                        if mask.shape != (h, w):
                            print(f"[DEBUG] Resizing mask from {mask.shape} to {(h, w)}")
                            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

                        if label == 'lanes':
                            lane_mask = np.maximum(lane_mask, mask)
                        elif label == 'drivableArea':
                            drivable_mask = np.maximum(drivable_mask, mask)

                # Apply lane priority: remove drivable pixels where lanes exist
                drivable_mask = np.where(lane_mask > 0, 0, drivable_mask)

                # Create overlay
                overlay = base_img.copy().astype(np.float32)
                alpha = 0.3

                # Apply lane overlay
                if np.any(lane_mask):
                    color_lane = self.get_object_color(1)
                    overlay = overlay * (1 - alpha * lane_mask[..., None]) + (color_lane * 255 * lane_mask[..., None]) * alpha
                    print(f"[DEBUG] Applied lane overlay to {np.sum(lane_mask)} pixels")

                # Apply drivable area overlay
                if np.any(drivable_mask):
                    color_drivable = self.get_object_color(2)
                    overlay = overlay * (1 - alpha * drivable_mask[..., None]) + (color_drivable * 255 * drivable_mask[..., None]) * alpha
                    print(f"[DEBUG] Applied drivable overlay to {np.sum(drivable_mask)} pixels")

                overlay = np.clip(overlay, 0, 255).astype(np.uint8)

                # Encode as PNG and return
                _, png_data = cv2.imencode('.png', overlay)
                return FileResponse(
                    BytesIO(png_data.tobytes()),
                    media_type="image/png",
                    filename="annotated_image.png"
                )
            except Exception as e:
                print(f"Error in download_annotated_image: {e}")
                import traceback
                traceback.print_exc()
                return JSONResponse({"error": str(e)}, status_code=500)
        
        @self.app.get("/download_video")
        async def download_video():
            """Download backend-generated annotated video using frontend masks"""
            try:
                if not hasattr(self, 'frontend_masks') or not self.frontend_masks:
                    return JSONResponse({"error": "No annotation masks available. Please annotate and save first."}, status_code=400)
                
                if not self.VIDEO_PATH or not os.path.exists(self.VIDEO_PATH):
                    return JSONResponse({"error": "No video available for download."}, status_code=400)
                
                # Get all frame files
                frame_files = sorted([
                    f for f in os.listdir(self.VIDEO_PATH) if f.endswith('.jpg')
                ], key=lambda x: int(os.path.splitext(x)[0]))
                
                if not frame_files:
                    return JSONResponse({"error": "No video frames found."}, status_code=400)
                
                # Create output directory for annotated frames
                output_dir = os.path.join("output", "annotated_video_frames")
                os.makedirs(output_dir, exist_ok=True)
                
                # Process each frame
                for frame_idx, frame_file in enumerate(frame_files):
                    frame_path = os.path.join(self.VIDEO_PATH, frame_file)
                    base_img = cv2.imread(frame_path)
                    
                    if base_img is None:
                        continue
                    
                    h, w = base_img.shape[:2]
                    lane_mask = np.zeros((h, w), dtype=np.uint8)
                    drivable_mask = np.zeros((h, w), dtype=np.uint8)
                    
                    # Get masks for this frame
                    masks_to_process = []
                    if isinstance(self.frontend_masks, dict):
                        masks_to_process = self.frontend_masks.get(frame_idx, [])
                    else:
                        # If requested, apply same masks to all frames; else only first frame
                        masks_to_process = self.frontend_masks if getattr(self, 'apply_masks_all_frames', False) or frame_idx == 0 else []
                    
                    print(f"[DEBUG] Processing frame {frame_idx}: {len(masks_to_process)} masks")
                    
                    # Process masks for this frame
                    for mask in masks_to_process:
                        label = mask.get('label', None)
                        points = mask.get('points', [])
                        
                        # Create temporary mask for this annotation
                        temp_mask = np.zeros((h, w), dtype=np.uint8)
                        
                        for idx in points:
                            if not isinstance(idx, (int, np.integer)):
                                continue
                            x = (idx // 4) % w
                            y = (idx // 4) // w
                            if 0 <= x < w and 0 <= y < h:
                                temp_mask[y, x] = 1

                        # Fill small gaps
                        kernel = np.ones((5,5), np.uint8)
                        temp_mask = cv2.morphologyEx(temp_mask, cv2.MORPH_CLOSE, kernel)
                        temp_mask = cv2.morphologyEx(temp_mask, cv2.MORPH_DILATE, kernel)

                        if label == 'lanes':
                            lane_mask = np.maximum(lane_mask, temp_mask)
                        elif label == 'drivableArea':
                            drivable_mask = np.maximum(drivable_mask, temp_mask)
                    
                    # Apply lane priority
                    drivable_mask = np.where(lane_mask == 1, 0, drivable_mask)
                    
                    # Create overlay if there are any annotations
                    if np.any(lane_mask) or np.any(drivable_mask):
                        overlay = base_img.copy().astype(np.float32)
                        alpha = 0.3
                        
                        # Apply lane overlay
                        if np.any(lane_mask):
                            color_lane = self.get_object_color(1)
                            overlay = overlay * (1 - alpha * lane_mask[..., None]) + (color_lane * 255 * lane_mask[..., None]) * alpha
                        
                        # Apply drivable area overlay
                        if np.any(drivable_mask):
                            color_drivable = self.get_object_color(2)
                            overlay = overlay * (1 - alpha * drivable_mask[..., None]) + (color_drivable * 255 * drivable_mask[..., None]) * alpha
                        
                        overlay = np.clip(overlay, 0, 255).astype(np.uint8)
                    else:
                        overlay = base_img
                    
                    # Save annotated frame
                    output_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
                    cv2.imwrite(output_path, overlay)
                
                # Create video from annotated frames
                video_output_path = os.path.join("output", "annotated_video.mp4")
                frame_pattern = os.path.join(output_dir, "frame_%06d.jpg")
                fps = self.FPS if self.FPS > 0 else 30
                
                import subprocess
                cmd = [
                    "ffmpeg", "-y", "-framerate", str(fps),
                    "-i", frame_pattern,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    video_output_path
                ]
                
                subprocess.run(cmd, check=True, capture_output=True)
                
                # Return the video file
                if os.path.exists(video_output_path):
                    return FileResponse(
                        video_output_path,
                        media_type="video/mp4",
                        filename="annotated_video.mp4"
                    )
                else:
                    return JSONResponse({"error": "Failed to create annotated video"}, status_code=500)
                
            except Exception as e:
                print(f"Error in download_video: {e}")
                return JSONResponse({"error": str(e)}, status_code=500)

        @self.app.post("/export_video")
        async def export_video():
            """Generate and return annotated video (same logic as download_video)"""
            try:
                if not hasattr(self, 'frontend_masks') or not self.frontend_masks:
                    return JSONResponse({"error": "No annotation masks available. Please annotate and save first."}, status_code=400)
                if not self.VIDEO_PATH or not os.path.exists(self.VIDEO_PATH):
                    return JSONResponse({"error": "No video available for download."}, status_code=400)

                # Get all frame files
                frame_files = sorted([
                    f for f in os.listdir(self.VIDEO_PATH) if f.endswith('.jpg')
                ], key=lambda x: int(os.path.splitext(x)[0]))

                if not frame_files:
                    return JSONResponse({"error": "No video frames found."}, status_code=400)

                # Create output directory for annotated frames
                output_dir = os.path.join("output", "annotated_video_frames")
                os.makedirs(output_dir, exist_ok=True)

                # Process each frame
                for frame_idx, frame_file in enumerate(frame_files):
                    frame_path = os.path.join(self.VIDEO_PATH, frame_file)
                    base_img = cv2.imread(frame_path)
                    if base_img is None:
                        continue

                    h, w = base_img.shape[:2]
                    lane_mask = np.zeros((h, w), dtype=np.uint8)
                    drivable_mask = np.zeros((h, w), dtype=np.uint8)

                    # Select masks for this frame
                    if isinstance(self.frontend_masks, dict):
                        masks_to_process = self.frontend_masks.get(frame_idx, [])
                    else:
                        masks_to_process = self.frontend_masks if getattr(self, 'apply_masks_all_frames', False) or frame_idx == 0 else []

                    # Apply masks
                    for mask in masks_to_process:
                        label = mask.get('label', None)
                        points = mask.get('points', [])
                        temp_mask = np.zeros((h, w), dtype=np.uint8)
                        for idx in points:
                            if not isinstance(idx, (int, np.integer)):
                                continue
                            # If idx is RGBA (from UI), convert to single-channel pixel index
                            if idx % 4 != 0:
                                idx = idx - (idx % 4)
                            x = (idx // 4) % w
                            y = (idx // 4) // w
                            if 0 <= x < w and 0 <= y < h:
                                temp_mask[y, x] = 1
                        kernel = np.ones((5,5), np.uint8)
                        temp_mask = cv2.morphologyEx(temp_mask, cv2.MORPH_CLOSE, kernel)
                        temp_mask = cv2.morphologyEx(temp_mask, cv2.MORPH_DILATE, kernel)
                        if label == 'lanes':
                            lane_mask = np.maximum(lane_mask, temp_mask)
                        elif label == 'drivableArea':
                            drivable_mask = np.maximum(drivable_mask, temp_mask)

                    # Lane priority
                    drivable_mask = np.where(lane_mask == 1, 0, drivable_mask)

                    # Compose overlay
                    overlay = base_img.copy().astype(np.float32)
                    alpha = 0.3
                    if np.any(lane_mask):
                        color_lane = self.get_object_color(1)
                        overlay = overlay * (1 - alpha * lane_mask[..., None]) + (color_lane * 255 * lane_mask[..., None]) * alpha
                    if np.any(drivable_mask):
                        color_drivable = self.get_object_color(2)
                        overlay = overlay * (1 - alpha * drivable_mask[..., None]) + (color_drivable * 255 * drivable_mask[..., None]) * alpha
                    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

                    # Save annotated frame
                    output_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
                    cv2.imwrite(output_path, overlay)

                # Encode video via ffmpeg
                video_output_path = os.path.join("output", "annotated_video.mp4")
                frame_pattern = os.path.join(output_dir, "frame_%06d.jpg")
                fps = self.FPS if self.FPS > 0 else 30
                import subprocess
                cmd = [
                    "ffmpeg", "-y", "-framerate", str(fps),
                    "-i", frame_pattern,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    video_output_path
                ]
                subprocess.run(cmd, check=True, capture_output=True)

                if os.path.exists(video_output_path):
                    return FileResponse(video_output_path, media_type="video/mp4", filename="annotated_video.mp4")
                return JSONResponse({"error": "Failed to create annotated video"}, status_code=500)
            except Exception as e:
                print(f"Error in export_video: {e}")
                return JSONResponse({"error": str(e)}, status_code=500)

    def __init__(self):
        self.app = FastAPI(title="Enhanced SAM2 Video Annotation Server", debug=True)
        self.setup_cors()
        # Initialize device
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        print(f'Using device: {self.device}')

        # Global state variables
        self.GLOBAL_IMAGE = None
        self.GLOBAL_MASK = None
        self.GLOBAL_ZIPBUFFER = None
        self.VIDEO_NAME = ""
        self.VIDEO_PATH = ""
        self.FPS = 0
        self.inference_state = None

        # Annotation state
        self.input_point = []
        self.input_label = []
        self.masks = []
        self.segmented_mask = []
        self.interactive_mask = []
        self.mask_input = None

        # Store masks from frontend for video export
        self.frontend_masks = []
        # When True, apply same frontend masks to all frames during video download
        self.apply_masks_all_frames = False

    def __init__(self):
        self.app = FastAPI(title="Enhanced SAM2 Video Annotation Server", debug=True)
        self.setup_cors()
        # Initialize device
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        print(f'Using device: {self.device}')

        # Global state variables
        self.GLOBAL_IMAGE = None
        self.GLOBAL_MASK = None
        self.GLOBAL_ZIPBUFFER = None
        self.VIDEO_NAME = ""
        self.VIDEO_PATH = ""
        self.FPS = 0
        self.inference_state = None

        # Annotation state
        self.input_point = []
        self.input_label = []
        self.masks = []
        self.segmented_mask = []
        self.interactive_mask = []
        self.mask_input = None

        # Initialize both SAM1 and SAM2 models
        self.setup_sam_models()

        # Setup routes
        self.setup_routes()
        
    def setup_cors(self):
        """Setup CORS middleware"""
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    
    def setup_sam_models(self):
        """Initialize both SAM1 and SAM2 models"""
        # --- SAM1 ---
        sam1_checkpoint = "sam_vit_b_01ec64.pth"  # Use smaller model checkpoint
        sam1_type = "vit_b"  # Use smaller model type
        sam1_model = sam_model_registry[sam1_type](checkpoint=sam1_checkpoint)
        sam1_model = sam1_model.to(self.device)
        self.sam1_predictor = SamPredictor(sam1_model)

        # --- SAM2 ---
        sam2_checkpoint = "sam2_hiera_tiny.pt"
        model_cfg = "sam2_hiera_t.yaml"
        sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=self.device)
        sam2_model = sam2_model.to(self.device)
        self.sam2_predictor = SAM2ImagePredictor(sam2_model)
        self.vid_predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint, device=self.device)
        if hasattr(self.vid_predictor, 'to'):
            self.vid_predictor = self.vid_predictor.to(self.device)
        self.mask_generator = SAM2AutomaticMaskGenerator(sam2_model)
        print("SAM1 and SAM2 models initialized successfully!")
    
    def setup_routes(self):

        @self.app.get("/download_annotated_image")
        async def download_annotated_image():
            """Download backend-generated annotated image using backend masks"""
            try:
                # Use the global image as base
                if self.GLOBAL_IMAGE is None:
                    return JSONResponse({"error": "No base image available."}, status_code=400)

                base_img = self.GLOBAL_IMAGE.copy()
                if isinstance(base_img, Image.Image):
                    base_img = np.array(base_img)

                h, w = base_img.shape[:2]
                lane_mask = np.zeros((h, w), dtype=np.uint8)
                drivable_mask = np.zeros((h, w), dtype=np.uint8)

                # Use backend masks instead of reconstructing from frontend pixel indices
                if hasattr(self, 'interactive_mask') and self.interactive_mask:
                    print(f"[DEBUG] Using {len(self.interactive_mask)} backend masks for download")

                    for mask_data in self.interactive_mask:
                        mask = mask_data['mask']
                        label = mask_data['label']

                        # Ensure mask is the right shape
                        if mask.shape != (h, w):
                            print(f"[DEBUG] Resizing mask from {mask.shape} to {(h, w)}")
                            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

                        if label == 'lanes':
                            lane_mask = np.maximum(lane_mask, mask)
                        elif label == 'drivableArea':
                            drivable_mask = np.maximum(drivable_mask, mask)

                # Apply lane priority: remove drivable pixels where lanes exist
                drivable_mask = np.where(lane_mask > 0, 0, drivable_mask)

                # Create overlay
                overlay = base_img.copy().astype(np.float32)
                alpha = 0.3

                # Apply lane overlay
                if np.any(lane_mask):
                    color_lane = self.get_object_color(1)
                    overlay = overlay * (1 - alpha * lane_mask[..., None]) + (color_lane * 255 * lane_mask[..., None]) * alpha
                    print(f"[DEBUG] Applied lane overlay to {np.sum(lane_mask)} pixels")

                # Apply drivable area overlay
                if np.any(drivable_mask):
                    color_drivable = self.get_object_color(2)
                    overlay = overlay * (1 - alpha * drivable_mask[..., None]) + (color_drivable * 255 * drivable_mask[..., None]) * alpha
                    print(f"[DEBUG] Applied drivable overlay to {np.sum(drivable_mask)} pixels")

                overlay = np.clip(overlay, 0, 255).astype(np.uint8)

                # Encode as PNG and return
                _, png_data = cv2.imencode('.png', overlay)
                return FileResponse(
                    BytesIO(png_data.tobytes()),
                    media_type="image/png",
                    filename="annotated_image.png"
                )
            except Exception as e:
                print(f"Error in download_annotated_image: {e}")
                import traceback
                traceback.print_exc()
                return JSONResponse({"error": str(e)}, status_code=500)

        @self.app.post("/save_masks")
        async def save_masks(request: Request):
            """Save annotation masks from frontend"""
            try:
                data = await request.json()
                self.frontend_masks = data.get('masks', [])
                # Whether to apply these masks to all frames when exporting video
                self.apply_masks_all_frames = bool(data.get('apply_all_frames', False))
                print(f"[DEBUG] Saved {len(self.frontend_masks)} masks from frontend; apply_all_frames={self.apply_masks_all_frames}")
                return JSONResponse({"message": "Masks saved successfully"})
            except Exception as e:
                print(f"Error saving masks from frontend: {e}")
                return JSONResponse({"error": str(e)}, status_code=400)

        @self.app.post("/save_image_mask")
        async def save_image_mask(mask: UploadFile = File(...)):
            """Save image mask directly (like segDrawer5.html approach)"""
            try:
                # Read the mask image
                mask_content = await mask.read()
                mask_image = Image.open(BytesIO(mask_content))

                # Convert to PNG and return as downloadable file
                output = BytesIO()
                mask_image.save(output, format='PNG')
                output.seek(0)

                return FileResponse(
                    output,
                    media_type="image/png",
                    filename="annotation_mask.png"
                )
            except Exception as e:
                print(f"Error saving image mask: {e}")
                return JSONResponse({"error": str(e)}, status_code=500)

        @self.app.post("/export_video")
        async def export_video():
            """Generate and return annotated video using saved frontend masks"""
            try:
                if not self.VIDEO_PATH or not os.path.exists(self.VIDEO_PATH):
                    return JSONResponse({"error": "No video available for download."}, status_code=400)

                # Get all frame files
                frame_files = sorted([
                    f for f in os.listdir(self.VIDEO_PATH) if f.endswith('.jpg')
                ], key=lambda x: int(os.path.splitext(x)[0]))

                if not frame_files:
                    return JSONResponse({"error": "No video frames found."}, status_code=400)

                # Create/clean output directory for annotated frames
                output_dir = os.path.join("output", "annotated_video_frames")
                os.makedirs(output_dir, exist_ok=True)
                for f in os.listdir(output_dir):
                    if f.endswith('.jpg'):
                        try:
                            os.remove(os.path.join(output_dir, f))
                        except Exception:
                            pass

                used_sam2 = False
                # Prefer SAM2 propagation when inference_state + backend masks available
                if self.inference_state is not None and hasattr(self, 'interactive_mask') and len(self.interactive_mask) > 0:
                    try:
                        # Reset state and seed masks for frame 0
                        self.vid_predictor.reset_state(self.inference_state)
                        first_frame = cv2.imread(os.path.join(self.VIDEO_PATH, frame_files[0]))
                        fh, fw = first_frame.shape[:2]
                        # Seed each label mask
                        for mask_data in self.interactive_mask:
                            label = mask_data.get('label', None)
                            obj_id = 1 if label == 'lanes' else 2
                            mask = mask_data.get('mask')
                            if mask is None:
                                continue
                            mask_bin = (mask > 0).astype(np.uint8)
                            if mask_bin.shape != (fh, fw):
                                mask_bin = cv2.resize(mask_bin, (fw, fh), interpolation=cv2.INTER_NEAREST)
                            # Add as seed on frame 0
                            try:
                                _ = self.vid_predictor.add_new_mask(
                                    inference_state=self.inference_state,
                                    frame_idx=0,
                                    obj_id=obj_id,
                                    mask=mask_bin
                                )
                            except Exception as _e:
                                print(f"[WARN] add_new_mask failed for obj {obj_id}: {_e}")

                        # Propagate across video
                        video_segments = {}
                        for out_frame_idx, out_obj_ids, out_mask_logits in self.vid_predictor.propagate_in_video(self.inference_state):
                            masks_dict = {}
                            for i, out_obj_id in enumerate(out_obj_ids):
                                m = (out_mask_logits[i] > 0.0).cpu().numpy()
                                # Squeeze to 2D if needed
                                if m.ndim == 3 and m.shape[0] == 1:
                                    m = m[0]
                                m = m.astype(np.uint8)
                                masks_dict[out_obj_id] = m
                            # Lane priority: zero drivable where lane exists
                            if 1 in masks_dict and 2 in masks_dict:
                                masks_dict[2] = np.where(masks_dict[1] == 1, 0, masks_dict[2]).astype(np.uint8)
                            video_segments[out_frame_idx] = masks_dict

                        # Compose overlays per frame
                        for frame_idx, frame_file in enumerate(frame_files):
                            frame_path = os.path.join(self.VIDEO_PATH, frame_file)
                            base_img = cv2.imread(frame_path)
                            if base_img is None:
                                continue
                            h, w = base_img.shape[:2]
                            lane_mask = np.zeros((h, w), dtype=np.uint8)
                            drivable_mask = np.zeros((h, w), dtype=np.uint8)
                            masks_dict = video_segments.get(frame_idx, {})
                            if 1 in masks_dict:
                                m = masks_dict[1]
                                if m.shape != (h, w):
                                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                                lane_mask = m
                            if 2 in masks_dict:
                                m = masks_dict[2]
                                if m.shape != (h, w):
                                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                                drivable_mask = m
                            # Lane priority already applied, but enforce again
                            drivable_mask = np.where(lane_mask == 1, 0, drivable_mask)
                            overlay = base_img.copy().astype(np.float32)
                            alpha = 0.3
                            if np.any(lane_mask):
                                color_lane = self.get_object_color(1)
                                overlay = overlay * (1 - alpha * lane_mask[..., None]) + (color_lane * 255 * lane_mask[..., None]) * alpha
                            if np.any(drivable_mask):
                                color_drivable = self.get_object_color(2)
                                overlay = overlay * (1 - alpha * drivable_mask[..., None]) + (color_drivable * 255 * drivable_mask[..., None]) * alpha
                            overlay = np.clip(overlay, 0, 255).astype(np.uint8)
                            output_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
                            cv2.imwrite(output_path, overlay)
                        used_sam2 = True
                    except Exception as e:
                        print(f"[WARN] SAM2 propagation failed, falling back to frontend masks: {e}")

                if not used_sam2:
                    # Fallback: reconstruct from frontend masks
                    if not hasattr(self, 'frontend_masks') or not self.frontend_masks:
                        return JSONResponse({"error": "No annotation masks available. Please annotate and save first."}, status_code=400)

                    for frame_idx, frame_file in enumerate(frame_files):
                        frame_path = os.path.join(self.VIDEO_PATH, frame_file)
                        base_img = cv2.imread(frame_path)
                        if base_img is None:
                            continue

                        h, w = base_img.shape[:2]
                        lane_mask = np.zeros((h, w), dtype=np.uint8)
                        drivable_mask = np.zeros((h, w), dtype=np.uint8)

                        # Select masks for this frame
                        if isinstance(self.frontend_masks, dict):
                            masks_to_process = self.frontend_masks.get(frame_idx, [])
                        else:
                            masks_to_process = self.frontend_masks if getattr(self, 'apply_masks_all_frames', False) or frame_idx == 0 else []

                        # Apply masks
                        for mask in masks_to_process:
                            label = mask.get('label', None)
                            points = mask.get('points', [])
                            temp_mask = np.zeros((h, w), dtype=np.uint8)
                            for idx in points:
                                if not isinstance(idx, (int, np.integer)):
                                    continue
                                if idx % 4 != 0:
                                    idx = idx - (idx % 4)
                                x = (idx // 4) % w
                                y = (idx // 4) // w
                                if 0 <= x < w and 0 <= y < h:
                                    temp_mask[y, x] = 1
                            kernel = np.ones((5,5), np.uint8)
                            temp_mask = cv2.morphologyEx(temp_mask, cv2.MORPH_CLOSE, kernel)
                            temp_mask = cv2.morphologyEx(temp_mask, cv2.MORPH_DILATE, kernel)
                            if label == 'lanes':
                                lane_mask = np.maximum(lane_mask, temp_mask)
                            elif label == 'drivableArea':
                                drivable_mask = np.maximum(drivable_mask, temp_mask)

                        # Lane priority
                        drivable_mask = np.where(lane_mask == 1, 0, drivable_mask)

                        # Compose overlay
                        overlay = base_img.copy().astype(np.float32)
                        alpha = 0.3
                        if np.any(lane_mask):
                            color_lane = self.get_object_color(1)
                            overlay = overlay * (1 - alpha * lane_mask[..., None]) + (color_lane * 255 * lane_mask[..., None]) * alpha
                        if np.any(drivable_mask):
                            color_drivable = self.get_object_color(2)
                            overlay = overlay * (1 - alpha * drivable_mask[..., None]) + (color_drivable * 255 * drivable_mask[..., None]) * alpha
                        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

                        # Save annotated frame
                        output_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
                        cv2.imwrite(output_path, overlay)

                # Encode video via ffmpeg
                video_output_path = os.path.join("output", "annotated_video.mp4")
                frame_pattern = os.path.join(output_dir, "frame_%06d.jpg")
                fps = self.FPS if self.FPS > 0 else 30
                import subprocess
                cmd = [
                    "ffmpeg", "-y", "-framerate", str(fps),
                    "-i", frame_pattern,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    video_output_path
                ]
                subprocess.run(cmd, check=True, capture_output=True)

                if os.path.exists(video_output_path):
                    return FileResponse(video_output_path, media_type="video/mp4", filename="annotated_video.mp4")
                return JSONResponse({"error": "Failed to create annotated video"}, status_code=500)
            except Exception as e:
                print(f"Error in export_video: {e}")
                return JSONResponse({"error": str(e)}, status_code=500)
        """Setup all API routes"""
        
        @self.app.get("/", response_class=HTMLResponse)
        async def read_index():
            """Serve the main HTML interface"""
            return self.read_content('segDrawer 2.html')
        
        @self.app.get("/assets/{path}/{file_name}", response_class=FileResponse)
        async def read_assets(path, file_name):
            """Serve static assets"""
            return f"assets/{path}/{file_name}"
        
        @self.app.post("/image")
        async def process_images(image: UploadFile = File(...)):
            """Process uploaded image for annotation (uses SAM1)"""
            self.segmented_mask = []
            self.interactive_mask = []
            # Read image data
            image_data = await image.read()
            image_data = BytesIO(image_data)
            img = np.array(Image.open(image_data))
            print("Received image shape:", img.shape)
            
            # Store original size before any processing
            self.ORIGINAL_SIZE = img.shape[:2]
            
            # Downscale image if too large (to 512x512 max)
            max_dim = 512
            h, w = img.shape[:2]
            if h > max_dim or w > max_dim:
                scale = max_dim / max(h, w)
                new_h, new_w = int(h * scale), int(w * scale)
                img = cv2.resize(img, (new_w, new_h))
                print(f"Downscaled image to: {img.shape}")
            
            # Store global image (remove alpha channel if present)
            self.GLOBAL_IMAGE = img[:,:,:-1] if img.shape[2] == 4 else img[:,:,:3]
            self.GLOBAL_MASK = None
            self.GLOBAL_ZIPBUFFER = None
            # Set image for SAM1 predictor
            self.sam1_predictor.set_image(self.GLOBAL_IMAGE)
            # Return final image size to frontend for mask sync
            return JSONResponse(
                content={
                    "message": "Image received successfully (SAM1)",
                    "image_shape": self.GLOBAL_IMAGE.shape
                },
                status_code=200,
            )
        
        @self.app.post("/video")
        async def obtain_videos(
            video: UploadFile = File(...),
            max_frames: int = 30,
            frame_stride: int = 1
        ):
            """Process uploaded video for annotation with limited frames to prevent memory issues"""
            try:
                # Read video data
                video_data = await video.read()
                # Write to temporary file
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                temp_file.write(video_data)
                temp_file.close()
                # Clean up previous video
                if self.VIDEO_NAME != "":
                    try:
                        os.unlink(self.VIDEO_NAME)
                    except Exception as e:
                        print(f"Warning: Could not delete previous video: {e}")
                self.VIDEO_NAME = temp_file.name
                self.VIDEO_PATH = os.path.join('./output', self.VIDEO_NAME.split("/")[-1].split(".")[0])
                # Clean up old frames
                if os.path.exists(self.VIDEO_PATH):
                    for f in os.listdir(self.VIDEO_PATH):
                        if f.endswith('.jpg'):
                            try:
                                os.remove(os.path.join(self.VIDEO_PATH, f))
                            except Exception as e:
                                print(f"Warning: Could not delete old frame {f}: {e}")
                else:
                    os.makedirs(self.VIDEO_PATH, exist_ok=True)
                # Extract frames
                cap = cv2.VideoCapture(self.VIDEO_NAME)
                if not cap.isOpened():
                    raise RuntimeError("Failed to open uploaded video file. Please check the file format.")
                frame_count = 0
                while cap.isOpened() and frame_count < max_frames:
                    frame_idx = frame_count * frame_stride
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        if frame_count == 0:
                            raise RuntimeError("No frames could be read from the uploaded video. Please check the file.")
                        break
                    cv2.imwrite(f"{self.VIDEO_PATH}/{frame_count:06d}.jpg", frame)
                    frame_count += 1
                self.FPS = cap.get(cv2.CAP_PROP_FPS) or 25
                cap.release()
                if frame_count == 0:
                    raise RuntimeError("No frames extracted from video. Please upload a valid video file.")
                # Initialize video predictor inference state
                try:
                    self.inference_state = self.vid_predictor.init_state(video_path=self.VIDEO_PATH)
                    if self.inference_state is None:
                        raise RuntimeError("Failed to initialize inference state")
                    
                    # Completely reset the video predictor state
                    self.vid_predictor.reset_state(self.inference_state)
                    
                    # Clear all previous annotation state for new video
                    self.input_point = []
                    self.input_label = []
                    self.masks = []
                    self.segmented_mask = []
                    self.interactive_mask = []
                    self.mask_input = None
                    if hasattr(self, 'frontend_masks'):
                        self.frontend_masks = {}
                    
                    # Clear any additional video predictor state by reinitializing if needed
                    try:
                        # Force clear any cached objects in the video predictor
                        if hasattr(self.vid_predictor, '_obj_id_to_info'):
                            self.vid_predictor._obj_id_to_info = {}
                        if hasattr(self.vid_predictor, '_click_counts'):
                            self.vid_predictor._click_counts = {}
                        # Re-initialize inference state to ensure clean state
                        self.inference_state = self.vid_predictor.init_state(video_path=self.VIDEO_PATH)
                        self.vid_predictor.reset_state(self.inference_state)
                    except Exception as inner_e:
                        print(f"Warning: Could not clear additional predictor state: {inner_e}")
                    
                    # Debug: Verify state is cleared
                    print(f"[DEBUG] After clearing - interactive_mask: {len(self.interactive_mask)}, segmented_mask: {len(self.segmented_mask)}")
                    print(f"[DEBUG] After clearing - input_point: {len(self.input_point)}, input_label: {len(self.input_label)}")
                    print(f"[DEBUG] After clearing - masks: {len(self.masks)}")
                    
                    print(f"Video processed: {frame_count} frames extracted - annotation state cleared completely")
                    
                except Exception as e:
                    print(f"Error initializing inference state: {e}")
                    self.inference_state = None
                    return JSONResponse(
                        content={
                            "error": "Failed to initialize video inference state",
                            "message": str(e)
                        },
                        status_code=500,
                    )
                return JSONResponse(
                    content={
                        "message": f"Video uploaded and processed successfully. {frame_count} frames extracted.",
                        "total_frames": frame_count
                    },
                    status_code=200,
                )
            except Exception as e:
                print(f"Video upload error: {e}")
                return JSONResponse(
                    content={
                        "error": "Video upload or processing failed",
                        "message": str(e)
                    },
                    status_code=500,
                )
            
            return JSONResponse(
                content={"message": "Video uploaded successfully"},
                status_code=200,
            )
        
        @self.app.post("/reset_video_state")
        async def reset_video_state():
            """Reset SAM2 video predictor state when switching labels"""
            try:
                if hasattr(self, 'inference_state') and self.inference_state is not None:
                    # Reset the SAM2 video predictor state
                    self.vid_predictor.reset_state(self.inference_state)
                    
                    # Clear annotation state but keep video frames
                    self.interactive_mask = []
                    
                    print("[DEBUG] Video predictor state reset for label switch")
                    return JSONResponse({"message": "Video state reset successfully"}, status_code=200)
                else:
                    return JSONResponse({"message": "No video state to reset"}, status_code=200)
            except Exception as e:
                print(f"Error resetting video state: {e}")
                return JSONResponse({"error": str(e)}, status_code=500)
        
        @self.app.post("/click")
        async def click_images(request: Request):
            """Handle magic tool clicks for both image and video modes"""
            form_data = await request.form()
            type_data = form_data.getlist("type")
            click_data = form_data.getlist("click_list")
            object_type = form_data.get("object_type", None)
            is_video = form_data.get("is_video", "0")
            frame_idx = int(form_data.get("frame_idx", "0"))
            
            print(f"Debug - type_data: {type_data}")
            print(f"Debug - click_data: {click_data}")
            print(f"Debug - object_type: {object_type}")
            print(f"Debug - is_video: {is_video}")
            print(f"Debug - frame_idx: {frame_idx}")

            # Parse click coordinates
            point_coords = []
            try:
                if len(click_data) > 0:
                    last_click = click_data[-1]
                    if ',' in last_click:
                        coords = [float(x.strip()) for x in last_click.split(',') if x.strip()]
                        if len(coords) >= 2:
                            point_coords = [[coords[-2], coords[-1]]]
                print(f"Debug - parsed coords: {point_coords}")
            except Exception as e:
                print(f"Error parsing coordinate data: {e}")
                return JSONResponse(content={"error": f"Invalid coordinate data format: {e}"}, status_code=400)
            point_coords = np.array(point_coords, dtype=np.float32)

            # Always use label 1 for lanes, 2 for drivableArea
            obj_id = 1 if object_type == 'lanes' else 2
            
            if is_video == "1":
                if self.inference_state is None:
                    return JSONResponse(
                        content={"error": "No video state initialized"},
                        status_code=400
                    )
                try:
                    # Handle video click with SAM2
                    # Ensure point coordinates are in the correct format [N,2]
                    points = point_coords.reshape(-1, 2)
                    
                    print(f"Adding points {points} for frame {frame_idx}")
                    
                    try:
                        # Generate mask using video predictor
                        _, out_obj_ids, out_mask_logits = self.vid_predictor.add_new_points_or_box(
                            inference_state=self.inference_state,
                            frame_idx=frame_idx,
                            obj_id=obj_id,
                            points=points,  # Use 'points' instead of 'point_coords'
                            labels=np.array([1], dtype=np.int32)  # 1 for positive point
                        )
                        
                        print(f"Raw output shape: {out_mask_logits.shape if hasattr(out_mask_logits, 'shape') else 'unknown'}")
                        print(f"Raw output type: {type(out_mask_logits)}")

                        # Convert logits to binary mask
                        if isinstance(out_mask_logits, torch.Tensor):
                            mask = (out_mask_logits > 0.0).cpu().numpy()
                        elif isinstance(out_mask_logits, np.ndarray):
                            mask = (out_mask_logits > 0.0)
                        else:
                            raise ValueError(f"Unexpected type for out_mask_logits: {type(out_mask_logits)}")

                        # Fix mask shape: always get (H, W)
                        # Handle multiple mask candidates by selecting the first/best one
                        if len(mask.shape) == 4:
                            if mask.shape[0] > 1:
                                # Multiple mask candidates - select the first one
                                print(f"Multiple mask candidates ({mask.shape[0]}), selecting first one")
                                mask = mask[0]  # Take first candidate: (1, H, W)
                            if mask.shape[0] == 1 and mask.shape[1] == 1:
                                mask = mask[0, 0]  # (H, W)
                        elif len(mask.shape) == 3:
                            if mask.shape[0] > 1:
                                # Multiple mask candidates - select the first one
                                print(f"Multiple mask candidates ({mask.shape[0]}), selecting first one")
                                mask = mask[0]  # Take first candidate: (H, W)
                            elif mask.shape[0] == 1:
                                mask = mask[0]    # (H, W)
                        elif len(mask.shape) == 2:
                            pass  # already (H, W)
                        else:
                            raise ValueError(f"Unexpected mask shape after conversion: {mask.shape}")

                        # Convert to uint8 with proper scaling
                        mask = mask.astype(np.uint8) * 255

                        print(f"Generated mask shape: {mask.shape}, dtype: {mask.dtype}")
                        # Always squeeze mask before storing or returning
                        mask = np.squeeze(mask)
                        print(f"Squeezed mask shape: {mask.shape}, dtype: {mask.dtype}")
                    except Exception as e:
                        print(f"Error in video click processing: {str(e)}")
                        print(f"out_mask_logits type: {type(out_mask_logits)}")
                        if hasattr(out_mask_logits, 'shape'):
                            print(f"out_mask_logits shape: {out_mask_logits.shape}")
                        if hasattr(out_mask_logits, 'dtype'):
                            print(f"out_mask_logits dtype: {out_mask_logits.dtype}")
                        if isinstance(out_mask_logits, (list, tuple)):
                            print(f"out_mask_logits[0] type: {type(out_mask_logits[0])}")
                            if hasattr(out_mask_logits[0], 'shape'):
                                print(f"out_mask_logits[0] shape: {out_mask_logits[0].shape}")
                        raise
                    
                    # Convert mask to image using the processed 2D mask
                    if mask.ndim != 2:
                        raise ValueError(f"Processed mask must be 2D, got {mask.ndim}D with shape {mask.shape}")
                    mask_image = Image.fromarray(mask)
                    
                    # Store backend mask for later download/propagation
                    try:
                        mask_store = (mask > 0).astype(np.uint8)
                        mask_store_sq = np.squeeze(mask_store)
                        if mask_store_sq.ndim != 2:
                            raise ValueError(f"Video mask store shape invalid: {mask_store_sq.shape}")
                        label = 'lanes' if obj_id == 1 else 'drivableArea'
                        if not hasattr(self, 'interactive_mask'):
                            self.interactive_mask = []
                        self.interactive_mask.append({'mask': mask_store_sq, 'label': label})
                    except Exception as e2:
                        print(f"[WARN] Could not store video mask: {e2}")

                    # Convert to base64
                    mask_b64 = self.pil_image_to_base64(mask_image)
                    
                    return JSONResponse(
                        content={
                            "masks": mask_b64,
                            "message": "Video click processed successfully"
                        }
                    )
                except Exception as e:
                    print(f"Error processing video click: {e}")
                    return JSONResponse(
                        content={"error": f"Video click processing failed: {str(e)}"},
                        status_code=500
                    )
            
            # Handle image click (SAM1/SAM2)
            if object_type == 'lanes':
                point_labels = np.array([1], dtype=np.int32)
                mask_obj_label = 'lanes'
            elif object_type == 'drivableArea':
                point_labels = np.array([2], dtype=np.int32)
                mask_obj_label = 'drivableArea'
            else:
                point_labels = np.array([0], dtype=np.int32)
                mask_obj_label = None

            # Only SAM1/image annotation logic
            if self.GLOBAL_IMAGE is not None:
                if isinstance(self.GLOBAL_IMAGE, Image.Image):
                    img_array = np.array(self.GLOBAL_IMAGE)
                    if img_array.shape[2] == 4:
                        img_array = img_array[:, :, :3]
                    self.GLOBAL_IMAGE = img_array
                print(f"[DEBUG] Setting image for SAM1, shape: {self.GLOBAL_IMAGE.shape}")
                print(f"[DEBUG] Click coordinates: {point_coords}")
                print(f"[DEBUG] Point labels: {point_labels}")
                print(f"[DEBUG] Object type: {object_type}")
                self.sam1_predictor.set_image(self.GLOBAL_IMAGE)
                print("[DEBUG] Calling SAM1 predict")
                masks_, scores, logits = self.sam1_predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=True
                )
                print(f"[DEBUG] Got {len(masks_)} masks with scores {scores}")
                best_mask_idx = np.argmax(scores)
                masks_ = masks_[best_mask_idx:best_mask_idx+1]
                mask_to_use = masks_[0]
                print(f"[DEBUG] Mask shape: {mask_to_use.shape}, Image shape: {self.GLOBAL_IMAGE.shape}")
                if mask_to_use.shape[:2] != self.GLOBAL_IMAGE.shape[:2]:
                    print(f"[DEBUG] Resizing mask from {mask_to_use.shape} to {self.GLOBAL_IMAGE.shape[:2]}")
                    mask_to_use = cv2.resize(
                        mask_to_use.astype(np.uint8),
                        (self.GLOBAL_IMAGE.shape[1], self.GLOBAL_IMAGE.shape[0]),
                        interpolation=cv2.INTER_NEAREST
                    )
                mask_obj = (mask_to_use > 0.5).astype(np.uint8)
                mask_image = Image.fromarray(mask_obj.astype(np.uint8) * 255)
                mask_b64 = self.pil_image_to_base64(mask_image)
                # Store mask with correct label
                # Ensure mask is 2D before storing
                mask_obj_squeezed = np.squeeze(mask_obj)
                if mask_obj_squeezed.ndim != 2:
                    raise ValueError(f"Appended mask shape invalid: {mask_obj_squeezed.shape}")
                self.interactive_mask.append({'mask': mask_obj_squeezed, 'label': mask_obj_label})
                print(f"Magic tool: Added mask for SAM1, shape: {mask_obj.shape}, label: {mask_obj_label}")
                return JSONResponse(content={"masks": mask_b64, "message": "Magic tool prediction successful"}, status_code=200)
            else:
                return JSONResponse(content={"error": "No image uploaded. Please upload an image first."}, status_code=400)
        
        @self.app.post("/ini_seg")
        async def ini_seg(
            startX: int = Form(...),
            startY: int = Form(...),
            endX: int = Form(...),
            endY: int = Form(...),
            frame_idx: int = Form(0)
        ):
            """Initialize segmentation for video (compatible with segDrawer2.html)"""
            if self.inference_state is None:
                return JSONResponse(
                    content={"error": "No video loaded or inference state not initialized"},
                    status_code=400,
                )
            
            try:
                # For video, we use the video predictor instead of image predictor
                box = np.array([startX, startY, endX, endY], dtype=np.float32)
                
                # Add box to video predictor for the specified frame
                _, out_obj_ids, out_mask_logits = self.vid_predictor.add_new_points_or_box(
                    inference_state=self.inference_state,
                    frame_idx=frame_idx,
                    obj_id=1,  # Use object ID 1
                    box=box,
                )
                
                # Convert mask to PIL image
                mask = (out_mask_logits[0] > 0.0).cpu().numpy().astype(np.uint8) * 255
                mask_image = Image.fromarray(mask)
                
                # Convert to base64
                mask_b64 = self.pil_image_to_base64(mask_image)
                
                return JSONResponse(
                    content={
                        "masks": mask_b64,
                        "message": "Video segmentation initialized successfully"
                    },
                    status_code=200,
                )
                
            except Exception as e:
                print(f"Error in video initialization: {e}")
                return JSONResponse(
                    content={
                        "error": "Video segmentation initialization failed",
                        "message": str(e)
                    },
                    status_code=500,
                )
        
        @self.app.post("/finish_click")
        async def finish_click(mask_idx: int = Form(...)):
            """Finish magic tool interaction"""
            if self.interactive_mask:
                # Move from interactive to segmented
                self.segmented_mask.extend(self.interactive_mask)
                self.interactive_mask = []
            
            return JSONResponse(
                content={"message": "Click sequence finished"},
                status_code=200,
            )
        
        @self.app.post("/rect")
        async def rect_images(
            start_x: int = Form(...),
            start_y: int = Form(...),
            end_x: int = Form(...),
            end_y: int = Form(...)
        ):
            """Handle rectangular tool"""
            try:
                # Create bounding box
                box = np.array([[start_x, start_y, end_x, end_y]])

                # Check if we're in video mode or image mode
                if self.inference_state is not None and self.VIDEO_PATH:
                    # Video mode - use video predictor (SAM2)
                    _, out_obj_ids, out_mask_logits = self.vid_predictor.add_new_points_or_box(
                        inference_state=self.inference_state,
                        frame_idx=0,  # Use first frame
                        obj_id=2,  # Use object ID 2 for rectangle
                        box=box[0],  # Remove extra dimension
                    )
                    mask = (out_mask_logits[0] > 0.0).cpu().numpy()
                else:
                    # Image mode - use SAM1 predictor
                    if self.GLOBAL_IMAGE is None:
                        raise ValueError("No image loaded")
                    masks_, scores, logits = self.sam1_predictor.predict(
                        point_coords=None,
                        point_labels=None,
                        box=box,
                        multimask_output=False
                    )
                    mask = masks_[0]

                # Robustly squeeze/reshape mask to 2D
                mask = np.array(mask)
                while mask.ndim > 2:
                    mask = np.squeeze(mask, axis=0)
                if mask.ndim != 2:
                    raise ValueError(f"Rectangle tool: mask shape after squeeze is invalid: {mask.shape}")
                mask = (mask > 0).astype(np.uint8) * 255

                # Convert mask to PIL image
                mask_image = Image.fromarray(mask)

                # Store segmented mask
                # Ensure mask is 2D before storing
                mask_bool = (mask > 0)
                mask_bool_squeezed = np.squeeze(mask_bool)
                if mask_bool_squeezed.ndim != 2:
                    raise ValueError(f"Appended mask shape invalid: {mask_bool_squeezed.shape}")
                self.segmented_mask.append(mask_bool_squeezed)

                # Convert to base64
                mask_b64 = self.pil_image_to_base64(mask_image)

                return JSONResponse(
                    content={
                        "masks": mask_b64,
                        "message": "Rectangle tool prediction successful"
                    },
                    status_code=200,
                )

            except RuntimeError as e:
                if "set_image" in str(e):
                    return JSONResponse(
                        content={
                            "error": "No image uploaded. Please upload an image first.",
                            "message": str(e)
                        },
                        status_code=400,
                    )
                else:
                    return JSONResponse(
                        content={
                            "error": "Rectangle tool prediction failed",
                            "message": str(e)
                        },
                        status_code=500,
                    )
            except Exception as e:
                print(f"Error in rectangle tool: {e}")
                return JSONResponse(
                    content={
                        "error": "Rectangle tool prediction failed",
                        "message": str(e)
                    },
                    status_code=500,
                )
        
        @self.app.post("/pencil_draw")
        async def pencil_draw(request: Request):
            """Handle pencil/drawing tool"""
            try:
                form_data = await request.form()

                # Get drawing path data
                path_data = form_data.get("path_data")
                if not path_data:
                    raise ValueError("No path data provided")

                # Parse path data (should be JSON string with coordinates)
                import json
                try:
                    paths = json.loads(path_data)
                except json.JSONDecodeError:
                    raise ValueError("Invalid path data format")

                # Create mask from drawing paths
                if self.GLOBAL_IMAGE is None:
                    raise ValueError("No image loaded")

                h, w = self.GLOBAL_IMAGE.shape[:2]
                mask = np.zeros((h, w), dtype=np.uint8)

                # Draw paths on mask
                for path in paths:
                    if 'points' in path:
                        points = np.array([[int(round(p['x'])), int(round(p['y']))] for p in path['points']], dtype=np.int32)
                        if len(points) > 1:
                            for i in range(len(points) - 1):
                                cv2.line(mask, tuple(points[i]), tuple(points[i+1]), 255, thickness=5)

                # Convert mask to PIL image
                mask_image = Image.fromarray(mask)

                # Store drawn mask for download/propagation
                # Ensure mask is 2D before storing
                mask_bool = mask.astype(bool)
                mask_bool_squeezed = np.squeeze(mask_bool)
                if mask_bool_squeezed.ndim != 2:
                    raise ValueError(f"Appended mask shape invalid: {mask_bool_squeezed.shape}")
                self.segmented_mask.append(mask_bool_squeezed)

                # Convert to base64
                mask_b64 = self.pil_image_to_base64(mask_image)

                return JSONResponse(
                    content={
                        "masks": mask_b64,
                        "message": "Pencil drawing successful"
                    },
                    status_code=200,
                )

            except Exception as e:
                print(f"Error in pencil drawing: {e}")
                return JSONResponse(
                    content={
                        "error": "Pencil drawing failed",
                        "message": str(e)
                    },
                    status_code=500,
                )
        
        @self.app.post("/everything")
        async def seg_everything():
            """Segment everything in the image"""
            if self.GLOBAL_MASK is not None:
                return JSONResponse(
                    content={
                        "masks": self.pil_image_to_base64(self.GLOBAL_MASK),
                        "zipfile": b64encode(self.GLOBAL_ZIPBUFFER.getvalue()).decode("utf-8"),
                        "message": "Images processed successfully"
                    },
                    status_code=200,
                )
            
            if self.GLOBAL_IMAGE is None:
                return JSONResponse(
                    content={"error": "No image loaded"},
                    status_code=400,
                )
            
            # Generate all masks
            masks = self.mask_generator.generate(self.GLOBAL_IMAGE)
            if not masks:
                return JSONResponse(
                    content={"error": "No masks found"},
                    status_code=400,
                )
            
            sorted_anns = sorted(masks, key=(lambda x: x['area']), reverse=True)
            print(f"Generated {len(sorted_anns)} masks")
            
            # Create combined mask image
            img = np.zeros((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1]), dtype=np.uint8)
            for idx, ann in enumerate(sorted_anns):
                img[ann['segmentation']] = (idx % 255) + 1
            
            self.GLOBAL_MASK = Image.fromarray(img)
            
            # Create ZIP file with segments
            zip_buffer = BytesIO()
            PIL_GLOBAL_IMAGE = Image.fromarray(self.GLOBAL_IMAGE)
            
            with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
                for idx, ann in enumerate(sorted_anns):
                    left, top, right, bottom = ann["bbox"][0], ann["bbox"][1], ann["bbox"][0] + ann["bbox"][2], ann["bbox"][1] + ann["bbox"][3]
                    cropped = PIL_GLOBAL_IMAGE.crop((left, top, right, bottom))
                    
                    transparent = Image.new("RGBA", cropped.size, (0, 0, 0, 0))
                    mask = Image.fromarray(ann["segmentation"].astype(np.uint8) * 255)
                    mask_cropped = mask.crop((left, top, right, bottom))
                    
                    result = Image.composite(cropped.convert("RGBA"), transparent, mask_cropped)
                    
                    result_bytes = BytesIO()
                    result.save(result_bytes, format="PNG")
                    result_bytes.seek(0)
                    zip_file.writestr(f"seg_{idx}.png", result_bytes.read())
            
            zip_buffer.seek(0)
            self.GLOBAL_ZIPBUFFER = zip_buffer
            
            return JSONResponse(
                content={
                    "masks": self.pil_image_to_base64(self.GLOBAL_MASK),
                    "zipfile": b64encode(self.GLOBAL_ZIPBUFFER.getvalue()).decode("utf-8"),
                    "message": "Everything segmented successfully"
                },
                status_code=200,
            )
        
        @self.app.post("/undo")
        async def undo_mask():
            """Undo last annotation"""
            if self.segmented_mask:
                self.segmented_mask.pop()
                return JSONResponse(
                    content={"message": "Undo successful"},
                    status_code=200,
                )
            else:
                return JSONResponse(
                    content={"message": "No mask to undo"},
                    status_code=200,
                )
        
        @self.app.post("/propagate_video")
        async def propagate_video():
            """Propagate annotations to entire video using SAM2"""
            if self.inference_state is None:
                return JSONResponse(
                    content={"error": "No video loaded or inference state not initialized"},
                    status_code=400,
                )
            
            try:
                # Propagate through video
                video_segments = {}
                for out_frame_idx, out_obj_ids, out_mask_logits in self.vid_predictor.propagate_in_video(self.inference_state):
                    # Build masks dict for this frame
                    masks_dict = {
                        out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                        for i, out_obj_id in enumerate(out_obj_ids)
                    }
                    # Enforce non-overlap: lane (1) takes priority over drivable area (2)
                    lane_mask = masks_dict.get(1, None)
                    drivable_mask = masks_dict.get(2, None)
                    if lane_mask is not None and drivable_mask is not None:
                        drivable_mask = np.where(lane_mask == 1, 0, drivable_mask)
                        masks_dict[2] = drivable_mask
                    video_segments[out_frame_idx] = masks_dict
                
                # Create output video with overlays
                frame_paths = sorted([
                    os.path.join(self.VIDEO_PATH, f) 
                    for f in os.listdir(self.VIDEO_PATH) 
                    if f.endswith('.jpg')
                ], key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                
                out_frames = []
                for frame_idx, frame_path in enumerate(frame_paths):
                    frame = cv2.imread(frame_path)
                    # Apply masks if available
                    if frame_idx in video_segments:
                        overlay = frame.copy().astype(np.float32)
                        # Collect all masks for this frame
                        masks_dict = video_segments[frame_idx]
                        lane_mask = masks_dict.get(1, None)
                        drivable_mask = masks_dict.get(2, None)
                        # Lane takes priority
                        if lane_mask is not None:
                            if lane_mask.ndim == 3 and lane_mask.shape[0] == 1:
                                lane_mask = lane_mask[0]
                            lane_mask = lane_mask.astype(np.uint8)
                            color_lane = self.get_object_color(1)
                            alpha = 0.3
                            overlay = overlay * (1 - alpha * lane_mask[..., None]) + \
                                     (color_lane * 255 * lane_mask[..., None]) * alpha
                        if drivable_mask is not None:
                            if drivable_mask.ndim == 3 and drivable_mask.shape[0] == 1:
                                drivable_mask = drivable_mask[0]
                            drivable_mask = drivable_mask.astype(np.uint8)
                            # Remove overlap: zero out drivable where lane exists
                            if lane_mask is not None:
                                drivable_mask = np.where(lane_mask == 1, 0, drivable_mask)
                            color_drivable = self.get_object_color(2)
                            alpha = 0.3
                            overlay = overlay * (1 - alpha * drivable_mask[..., None]) + \
                                     (color_drivable * 255 * drivable_mask[..., None]) * alpha
                        frame = overlay.astype(np.uint8)
                    # If frontend_masks are available, use them for video export
                        if hasattr(self, 'frontend_masks') and self.frontend_masks:
                            print(f"Using {len(self.frontend_masks)} frontend masks for video export.")
                            # Assume masks are in the format: [{points: [idx...], label: 'lanes'|'drivableArea'}]
                            # Reconstruct binary masks for each label
                            frame_files = sorted([
                                f for f in os.listdir(self.VIDEO_PATH) if f.endswith('.jpg')
                            ], key=lambda x: int(os.path.splitext(x)[0]))
                            if not frame_files:
                                return JSONResponse({"error": "No frames found in video directory."}, status_code=500)
                            first_frame = cv2.imread(os.path.join(self.VIDEO_PATH, frame_files[0]))
                            h, w = first_frame.shape[:2]
                            lane_mask = np.zeros((h, w), dtype=np.uint8)
                            drivable_mask = np.zeros((h, w), dtype=np.uint8)
                            for mask in self.frontend_masks:
                                label = mask.get('label', None)
                                if not label:
                                    label = 'lanes'
                                    mask['label'] = label
                                points = mask.get('points', [])
                                for idx in points:
                                    x = (idx // 4) % w
                                    y = (idx // 4) // w
                                    # Debug: validate pixel indices
                                    if x < 0 or x >= w or y < 0 or y >= h:
                                        print(f"[DEBUG] Invalid pixel index: idx={idx}, x={x}, y={y}, label={label}, w={w}, h={h}")
                                        continue
                                    if label == 'lanes':
                                        lane_mask[y, x] = 1
                                    elif label == 'drivableArea':
                                        drivable_mask[y, x] = 1
                            # Lane takes priority: zero out drivable where lane exists
                            drivable_mask = np.where(lane_mask == 1, 0, drivable_mask)
                            out_frames = []
                            for frame_file in frame_files:
                                frame = cv2.imread(os.path.join(self.VIDEO_PATH, frame_file))
                                if frame is None:
                                    continue
                                overlay = frame.copy().astype(np.float32)
                                alpha = 0.3
                                # Lane mask overlay
                                color_lane = self.get_object_color(1)
                                overlay = overlay * (1 - alpha * lane_mask[..., None]) + (color_lane * 255 * lane_mask[..., None]) * alpha
                                # Drivable area overlay
                                color_drivable = self.get_object_color(2)
                                overlay = overlay * (1 - alpha * drivable_mask[..., None]) + (color_drivable * 255 * drivable_mask[..., None]) * alpha
                                frame = overlay.astype(np.uint8)
                                out_frames.append(frame)
                            # Save output video
                            if out_frames:
                                from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
                                output_dir = './output'
                                output_video_path = os.path.join(output_dir, 'output_video.mp4')
                                os.makedirs(output_dir, exist_ok=True)
                                clip = ImageSequenceClip([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in out_frames], fps=self.FPS)
                                clip.write_videofile(output_video_path, fps=self.FPS, audio=False)
                                print(f"Output video saved to {output_video_path}")
                            return JSONResponse(
                                content={
                                    "message": f"Video export completed using frontend masks for {len(out_frames)} frames",
                                    "total_frames": len(out_frames)
                                },
                                status_code=200,
                            )
                        # Otherwise, fallback to old propagation logic
                        # Propagate through video
                        video_segments = {}
                        for out_frame_idx, out_obj_ids, out_mask_logits in self.vid_predictor.propagate_in_video(self.inference_state):
                            # Build masks dict for this frame
                            masks_dict = {
                                out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                                for i, out_obj_id in enumerate(out_obj_ids)
                            }
                            # Enforce non-overlap: lane (1) takes priority over drivable area (2)
                            lane_mask = masks_dict.get(1, None)
                            drivable_mask = masks_dict.get(2, None)
                            if lane_mask is not None and drivable_mask is not None:
                                drivable_mask = np.where(lane_mask == 1, 0, drivable_mask)
                                masks_dict[2] = drivable_mask
                            video_segments[out_frame_idx] = masks_dict
                        # Compose output video from annotated frames
                        out_frames = []
                        frame_files = sorted([
                            f for f in os.listdir(self.VIDEO_PATH) if f.endswith('.jpg')
                        ], key=lambda x: int(os.path.splitext(x)[0]))
                        for frame_idx, frame_file in enumerate(frame_files):
                            frame = cv2.imread(os.path.join(self.VIDEO_PATH, frame_file))
                            if frame is None:
                                continue
                            overlay = frame.copy().astype(np.float32)
                            # Collect all masks for this frame
                            masks_dict = video_segments[frame_idx]
                            lane_mask = masks_dict.get(1, None)
                            drivable_mask = masks_dict.get(2, None)
                            # Lane takes priority
                            if lane_mask is not None:
                                lane_mask = lane_mask.astype(np.uint8)
                                color_lane = self.get_object_color(1)
                                alpha = 0.3
                                overlay = overlay * (1 - alpha * lane_mask[..., None]) + \
                                         (color_lane * 255 * lane_mask[..., None]) * alpha
                            if drivable_mask is not None:
                                drivable_mask = drivable_mask.astype(np.uint8)
                                # Remove overlap: zero out drivable where lane exists
                                if lane_mask is not None:
                                    drivable_mask = np.where(lane_mask == 1, 0, drivable_mask)
                                color_drivable = self.get_object_color(2)
                                alpha = 0.3
                                overlay = overlay * (1 - alpha * drivable_mask[..., None]) + \
                                         (color_drivable * 255 * drivable_mask[..., None]) * alpha
                            frame = overlay.astype(np.uint8)
                            out_frames.append(frame)
                        # Save output video
                        if out_frames:
                            from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
                            output_dir = './output'
                            output_video_path = os.path.join(output_dir, 'output_video.mp4')
                            os.makedirs(output_dir, exist_ok=True)
                    
                            clip = ImageSequenceClip([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in out_frames], fps=self.FPS)
                            clip.write_videofile(output_video_path, fps=self.FPS, audio=False)
                    
                            print(f"Output video saved to {output_video_path}")
                
                        return JSONResponse(
                            content={
                                "message": f"Video propagation completed for {len(out_frames)} frames",
                                "total_frames": len(out_frames)
                            },
                            status_code=200,
                        )
            except Exception as e:
                return JSONResponse(
                    content={"error": f"Download failed: {str(e)}"},
                    status_code=500,
                )
        
        @self.app.get("/status")
        async def get_status():
            """Get current annotation status for debugging"""
            return JSONResponse(
                content={
                    "global_image_loaded": self.GLOBAL_IMAGE is not None,
                    "global_mask_exists": self.GLOBAL_MASK is not None,
                    "video_loaded": self.VIDEO_PATH != "",
                    "inference_state_ready": self.inference_state is not None,
                    "interactive_masks_count": len(self.interactive_mask),
                    "segmented_masks_count": len(self.segmented_mask),
                    "total_annotations": len(self.interactive_mask) + len(self.segmented_mask)
                },
                status_code=200,
            )
        
        @self.app.get("/download_results")
        async def download_results():
            """Download all annotation results as ZIP"""
            try:
                zip_buffer = BytesIO()
                files_added = 0
                
                with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                    
                    # Add global combined mask if available
                    if self.GLOBAL_MASK is not None:
                        mask_buffer = BytesIO()
                        self.GLOBAL_MASK.save(mask_buffer, format='PNG')
                        zip_file.writestr("combined_annotation_mask.png", mask_buffer.getvalue())
                        files_added += 1
                        print(f"Added combined mask to ZIP")
                    
                    # Strict non-overlap: lane pixels take priority, no pixel assigned to both
                    lane_mask = None
                    drivable_mask = None
                    for mask_obj in self.segmented_mask:
                        if isinstance(mask_obj, dict):
                            label = mask_obj.get('label', None)
                            mask = mask_obj.get('mask', None)
                            if label == 'lanes':
                                lane_mask = mask.astype(np.uint8)
                            elif label == 'drivableArea':
                                drivable_mask = mask.astype(np.uint8)
                    if lane_mask is not None and drivable_mask is not None:
                        # Remove overlap: set drivable area pixels to 0 where lane exists
                        drivable_mask = drivable_mask.copy()
                        drivable_mask[lane_mask > 0] = 0
                        combined_mask = np.zeros_like(lane_mask, dtype=np.uint8)
                        combined_mask[lane_mask > 0] = 1
                        combined_mask[drivable_mask > 0] = 2
                        mask_img = Image.fromarray(combined_mask * 127)  # 1=lane, 2=drivable, scale for visualization
                        mask_buffer = BytesIO()
                        mask_img.save(mask_buffer, format='PNG')
                        zip_file.writestr("final_non-overlap_mask.png", mask_buffer.getvalue())
                        files_added += 1
                        print("Added final non-overlap mask to ZIP")
                    # Export individual masks for reference
                    for i, mask_obj in enumerate(self.segmented_mask):
                        try:
                            if isinstance(mask_obj, dict):
                                mask = mask_obj.get('mask', None)
                                label = mask_obj.get('label', None)
                                mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
                                mask_buffer = BytesIO()
                                mask_img.save(mask_buffer, format='PNG')
                                zip_file.writestr(f"annotation_segment_{label}_{i+1}.png", mask_buffer.getvalue())
                                files_added += 1
                                print(f"Added segment {label} {i+1} to ZIP")
                        except Exception as e:
                            print(f"Error adding segment {i+1}: {e}")
                    
                    # Add original image if available
                    if self.GLOBAL_IMAGE is not None:
                        try:
                            orig_img = Image.fromarray(self.GLOBAL_IMAGE)
                            img_buffer = BytesIO()
                            orig_img.save(img_buffer, format='PNG')
                            zip_file.writestr("original_image.png", img_buffer.getvalue())
                            files_added += 1
                            print(f"Added original image to ZIP")
                        except Exception as e:
                            print(f"Error adding original image: {e}")
                
                print(f"ZIP created with {files_added} files")
                
                if files_added == 0:
                    return JSONResponse(
                        content={"error": "No annotation data available to download. Please annotate some regions first."},
                        status_code=400,
                    )
                
                zip_buffer.seek(0)
                
                # Create temporary file for download
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
                temp_file.write(zip_buffer.getvalue())
                temp_file.close()
                
                print(f"Created temp ZIP file: {temp_file.name}, size: {os.path.getsize(temp_file.name)} bytes")
                
                return FileResponse(
                    temp_file.name,
                    media_type="application/zip",
                    filename="annotation_results.zip"
                )
                
            except Exception as e:
                print(f"Download error: {e}")
                return JSONResponse(
                    content={"error": f"Download failed: {str(e)}"},
                    status_code=500,
                )
        
        @self.app.post("/download")
        async def download_annotated_video(mask: UploadFile = File(None)):
            """Process video with all annotation masks and return annotated video (OpenCV only)"""
            try:
                if self.VIDEO_PATH == "":
                    return JSONResponse(
                        content={"error": "No video loaded. Please upload a video first."},
                        status_code=400,
                    )
                # Combine all masks in segmented_mask and interactive_mask (logical OR)
                binary_mask = None
                all_masks = []
                if mask is not None:
                    mask_content = await mask.read()
                    mask_image = Image.open(BytesIO(mask_content)).convert('L')
                    mask_array = np.array(mask_image)
                    all_masks.append((mask_array > 128).astype(np.uint8))
                if self.segmented_mask:
                    # Separate lane and drivable area masks
                    lane_masks = []
                    drivable_masks = []
                    for m in self.segmented_mask:
                        mask = m['mask'] if isinstance(m, dict) else m
                        label = m['label'] if isinstance(m, dict) and 'label' in m else None
                        if label == 'lanes':
                            lane_masks.append(mask)
                        elif label == 'drivableArea':
                            drivable_masks.append(mask)
                    # Combine lane and drivable area masks with no overlap
                    if lane_masks:
                        lane_mask = np.logical_or.reduce(lane_masks).astype(np.uint8)
                    else:
                        lane_mask = None
                    if drivable_masks:
                        drivable_mask = np.logical_or.reduce(drivable_masks).astype(np.uint8)
                    else:
                        drivable_mask = None
                    # ENFORCE NON-OVERLAP BEFORE COMBINATION
                    if lane_mask is not None and drivable_mask is not None:
                        drivable_mask = np.where(lane_mask > 0, 0, drivable_mask)
                        all_masks = [lane_mask, drivable_mask]
                    elif lane_mask is not None:
                        all_masks = [lane_mask]
                    elif drivable_mask is not None:
                        all_masks = [drivable_mask]
                if self.interactive_mask:
                    # If interactive masks have label info, apply same logic
                    # Otherwise, just add them (assuming no overlap)
                    for m in self.interactive_mask:
                        mask = m['mask'] if isinstance(m, dict) else m
                        all_masks.append(mask.astype(np.uint8) if mask.dtype != np.uint8 else mask)
                if all_masks:
                    combined = np.zeros_like(all_masks[0], dtype=np.uint8)
                    for m in all_masks:
                        combined = np.logical_or(combined, m)
                    binary_mask = combined.astype(np.uint8)
                    print("Using combined annotation mask from all user annotations.")
                else:
                    return JSONResponse(
                        content={"error": "No mask uploaded and no annotation mask available. Please annotate first."},
                        status_code=400,
                    )
                if self.inference_state is not None:
                    try:
                        _, out_obj_ids, out_mask_logits = self.vid_predictor.add_new_mask(
                            inference_state=self.inference_state,
                            frame_idx=0,
                            obj_id=1,
                            mask=binary_mask
                        )
                        print(f"Added mask to video predictor for object {out_obj_ids}")
                        # Propagate the mask through the video
                        video_segments = {}
                        for out_frame_idx, out_obj_ids, out_mask_logits in self.vid_predictor.propagate_in_video(self.inference_state):
                            video_segments[out_frame_idx] = {
                                out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                                for i, out_obj_id in enumerate(out_obj_ids)
                            }
                        print(f"Propagated mask through {len(video_segments)} frames")
                        # Write annotated video using OpenCV only
                        frame_files = sorted([
                            f for f in os.listdir(self.VIDEO_PATH) if f.endswith('.jpg')
                        ], key=lambda x: int(os.path.splitext(x)[0]))
                        if not frame_files:
                            print(f"No frames found in {self.VIDEO_PATH}")
                            return JSONResponse(
                                content={"error": "No frames found in video directory."},
                                status_code=500,
                            )
                        first_frame = cv2.imread(os.path.join(self.VIDEO_PATH, frame_files[0]))
                        if first_frame is None:
                            print(f"Failed to read first frame: {frame_files[0]}")
                            return JSONResponse(
                                content={"error": "Failed to read first frame."},
                                status_code=500,
                            )
                        frame_height, frame_width = first_frame.shape[:2]
                        fps = self.FPS if self.FPS else 25
                        print(f"Output video properties: {fps} FPS, {frame_width}x{frame_height}")
                        temp_video_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        out_video = cv2.VideoWriter(temp_video_path, fourcc, fps, (frame_width, frame_height))
                        frames_written = 0
                        frame_idx_map = {int(os.path.splitext(f)[0]): f for f in frame_files}
                        max_idx = max(frame_idx_map.keys()) if frame_idx_map else -1
                        for idx in range(max_idx + 1):
                            fname = frame_idx_map.get(idx)
                            if fname is None:
                                print(f"Frame index {idx} missing in frame_files.")
                                continue
                            frame = cv2.imread(os.path.join(self.VIDEO_PATH, fname))
                            if frame is None or frame.shape[0] == 0 or frame.shape[1] == 0:
                                print(f"Invalid frame or empty dimensions for: {fname}")
                                continue
                            frame_height, frame_width = frame.shape[:2]
                            overlayed = False
                            if idx in video_segments:
                                masks_dict = video_segments[idx]
                                lane_mask = masks_dict.get(1, None)
                                drivable_mask = masks_dict.get(2, None)
                                # Fix mask shape: squeeze singleton dimensions
                                if lane_mask is not None and hasattr(lane_mask, 'shape'):
                                    # Squeeze singleton dimensions
                                    if lane_mask.ndim == 3 and lane_mask.shape[0] == 1:
                                        lane_mask = lane_mask[0]
                                        print(f"Squeezed lane_mask from 3D to 2D for frame {fname}")
                                    # Ensure mask shape matches frame shape, only if mask is valid 2D and frame dims are valid
                                    if len(lane_mask.shape) == 2 and lane_mask.shape != (frame_height, frame_width):
                                        if lane_mask.shape[0] > 0 and lane_mask.shape[1] > 0 and frame_width > 0 and frame_height > 0:
                                            lane_mask = cv2.resize(lane_mask.astype(np.uint8), (frame_width, frame_height), interpolation=cv2.INTER_NEAREST)
                                        else:
                                            print(f"Skipping invalid lane_mask resize for frame {fname}")
                                            lane_mask = None
                                    elif len(lane_mask.shape) != 2:
                                        print(f"Skipping non-2D lane_mask for frame {fname}, shape: {lane_mask.shape}")
                                        lane_mask = None
                                # Fix mask shape: squeeze singleton dimensions  
                                if drivable_mask is not None and hasattr(drivable_mask, 'shape'):
                                    # Squeeze singleton dimensions
                                    if drivable_mask.ndim == 3 and drivable_mask.shape[0] == 1:
                                        drivable_mask = drivable_mask[0]
                                        print(f"Squeezed drivable_mask from 3D to 2D for frame {fname}")
                                    # Ensure mask shape matches frame shape, only if mask is valid 2D and frame dims are valid
                                    if len(drivable_mask.shape) == 2 and drivable_mask.shape != (frame_height, frame_width):
                                        if drivable_mask.shape[0] > 0 and drivable_mask.shape[1] > 0 and frame_width > 0 and frame_height > 0:
                                            drivable_mask = cv2.resize(drivable_mask.astype(np.uint8), (frame_width, frame_height), interpolation=cv2.INTER_NEAREST)
                                        else:
                                            print(f"Skipping invalid drivable_mask resize for frame {fname}")
                                            drivable_mask = None
                                    elif len(drivable_mask.shape) != 2:
                                        print(f"Skipping non-2D drivable_mask for frame {fname}, shape: {drivable_mask.shape}")
                                        drivable_mask = None
                                # Lane takes priority, drivable already zeroed out in propagation
                                if lane_mask is not None:
                                    lane_mask = lane_mask.astype(np.uint8)
                                    overlay = np.zeros_like(frame)
                                    overlay[lane_mask > 0] = [0, 0, 255]  # Red for lane
                                    alpha = 0.7
                                    frame = cv2.addWeighted(frame, 1-alpha, overlay, alpha, 0)
                                    overlayed = True
                                if drivable_mask is not None:
                                    drivable_mask = drivable_mask.astype(np.uint8)
                                    overlay = np.zeros_like(frame)
                                    overlay[drivable_mask > 0] = [0, 165, 255]  # Orange for drivable area
                                    alpha = 0.7
                                    frame = cv2.addWeighted(frame, 1-alpha, overlay, alpha, 0)
                                    overlayed = True
                            else:
                                print(f"No mask for frame {idx} ({fname})")
                            out_video.write(frame)
                            frames_written += 1
                        out_video.release()
                        print(f"Created annotated video: {temp_video_path}, frames written: {frames_written}")
                        if frames_written == 0:
                            return JSONResponse(
                                content={"error": "No frames were written to the output video. Please check your input video and mask."},
                                status_code=500,
                            )
                        return FileResponse(
                            temp_video_path,
                            media_type="video/mp4",
                            filename="annotated_video.mp4"
                        )
                    except Exception as e:
                        print(f"Video processing error: {e}")
                        return JSONResponse(
                            content={"error": f"Video processing failed: {str(e)}"},
                            status_code=500,
                        )
                else:
                    return JSONResponse(
                        content={"error": "Video inference state not initialized. Please upload a video first."},
                        status_code=400,
                    )
            except Exception as e:
                print(f"Download endpoint error: {e}")
                return JSONResponse(
                    content={"error": f"Processing failed: {str(e)}"},
                    status_code=500,
                )
    
    def read_content(self, file_path: str) -> str:
        """Read file content"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def pil_image_to_base64(self, image):
        """Convert PIL image to base64 string"""
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_str = b64encode(buffered.getvalue()).decode("utf-8")
        return img_str
    
    def get_object_color(self, obj_id):
        """Get color for object ID (1=lane, 2=drivable area)"""
        if obj_id == 1:
            return np.array([147, 112, 219]) / 255.0  # purple
        elif obj_id == 2:
            return np.array([255, 140, 0]) / 255.0  # orange
        else:
            return np.array([0, 255, 0]) / 255.0  # green

    # --- Add postprocessing functions from server 5.py ---
    def pil_image_to_base64(self, image):
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_str = b64encode(buffered.getvalue()).decode("utf-8")
        return img_str

def process_lane_lines_from_mask(binary_mask):
    """Process lane binary mask to extract a single straight centerline"""
    print(f"Processing lane mask with {np.sum(binary_mask > 0)} pixels")
    if np.sum(binary_mask) == 0:
        return []
    y_coords, x_coords = np.where(binary_mask > 0)
    if len(y_coords) == 0:
        return []
    min_y, max_y = np.min(y_coords), np.max(y_coords)
    min_x, max_x = np.min(x_coords), np.max(x_coords)
    print(f"Lane bounding box: ({min_x}, {min_y}) to ({max_x}, {max_y})")
    centerline_points = []
    y_step = max(1, (max_y - min_y) // 20)
    for y in range(min_y, max_y + 1, y_step):
        y_mask = (y_coords >= y - 1) & (y_coords <= y + 1)
        if np.any(y_mask):
            x_at_y = x_coords[y_mask]
            center_x = int(np.mean(x_at_y))
            centerline_points.append([center_x, y])
    if len(centerline_points) >= 2:
        centerline = np.array(centerline_points).reshape(-1, 1, 2).astype(np.int32)
        print(f"Created centerline with {len(centerline_points)} points")
        return [centerline]
    elif len(y_coords) > 0:
        top_idx = np.argmin(y_coords)
        bottom_idx = np.argmax(y_coords)
        start_point = [int(x_coords[top_idx]), int(y_coords[top_idx])]
        end_point = [int(x_coords[bottom_idx]), int(y_coords[bottom_idx])]
        centerline_points = [start_point, end_point]
        centerline = np.array(centerline_points).reshape(-1, 1, 2).astype(np.int32)
        print(f"Created fallback straight line from {start_point} to {end_point}")
        return [centerline]
    return []

def process_drivable_area_from_mask(binary_mask):
    """Process drivable area binary mask to extract boundaries"""
    print(f"Processing drivable mask with {np.sum(binary_mask > 0)} pixels")
    if np.sum(binary_mask) == 0:
        return []
    kernel = np.ones((5,5), np.uint8)
    cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel)
    blurred_mask = cv2.GaussianBlur(cleaned_mask, (7, 7), 0)
    _, final_mask = cv2.threshold(blurred_mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"Found {len(contours)} drivable contours")
    boundaries = []
    for contour in contours:
        area = cv2.contourArea(contour)
        print(f"Drivable contour area: {area}")
        if area < 500:
            continue
        epsilon = 0.005 * cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, epsilon, True)
        boundaries.append(polygon)
    print(f"Returning {len(boundaries)} drivable boundaries")
    return boundaries

def process_combined_mask_server(mask_image_data):
    mask_image = np.array(Image.open(BytesIO(mask_image_data)))
    print(f"Mask image shape: {mask_image.shape}")
    print(f"Mask image dtype: {mask_image.dtype}")
    if len(mask_image.shape) == 2:
        mask_image = cv2.cvtColor(mask_image, cv2.COLOR_GRAY2BGR)
    elif len(mask_image.shape) == 3:
        if mask_image.shape[2] == 4:
            mask_image = cv2.cvtColor(mask_image, cv2.COLOR_RGBA2BGR)
        elif mask_image.shape[2] == 3:
            mask_image = cv2.cvtColor(mask_image, cv2.COLOR_RGB2BGR)
    print(f"Processed mask image shape: {mask_image.shape}")
    height, width = mask_image.shape[:2]
    result_image = np.zeros((height, width, 3), dtype=np.uint8)
    lane_color_bgr = np.array([255, 128, 0], dtype=np.uint8)
    lane_mask = cv2.inRange(mask_image, lane_color_bgr, lane_color_bgr)
    drivable_color_bgr = np.array([0, 128, 255], dtype=np.uint8)
    drivable_mask = cv2.inRange(mask_image, drivable_color_bgr, drivable_color_bgr)
    if np.sum(lane_mask) == 0:
        lower_lane = np.array([250, 120, 0], dtype=np.uint8)
        upper_lane = np.array([255, 135, 5], dtype=np.uint8)
        lane_mask = cv2.inRange(mask_image, lower_lane, upper_lane)
    if np.sum(drivable_mask) == 0:
        lower_drivable = np.array([0, 120, 250], dtype=np.uint8)
        upper_drivable = np.array([5, 135, 255], dtype=np.uint8)
        drivable_mask = cv2.inRange(mask_image, lower_drivable, upper_drivable)
    print(f"Lane mask pixels found: {np.sum(lane_mask > 0)}")
    print(f"Drivable mask pixels found: {np.sum(drivable_mask > 0)}")
    print("Processing lane lines from combined mask...")
    if np.any(lane_mask):
        lane_lines = process_lane_lines_from_mask(lane_mask)
        print(f"Found {len(lane_lines)} lane lines")
        for line in lane_lines:
            if len(line) > 1:
                cv2.polylines(result_image, [line], isClosed=False, color=(0, 255, 0), thickness=2)
    print("Processing drivable area boundaries from combined mask...")
    if np.any(drivable_mask):
        drivable_boundaries = process_drivable_area_from_mask(drivable_mask)
        print(f"Found {len(drivable_boundaries)} drivable area boundaries")
        for boundary in drivable_boundaries:
            cv2.polylines(result_image, [boundary], isClosed=True, color=(255, 0, 0), thickness=2)
    result_image = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
    return result_image
    
    def run(self, host: str = "0.0.0.0", port: int = 8080):
        """Run the server"""
        print(f"Starting Enhanced SAM2 Video Annotation Server on http://{host}:{port}")
        print("Features:")
        print("- Magic tool (point-based segmentation)")
        print("- Rectangular tool (bounding box segmentation)")
        print("- Pencil tool (manual drawing)")
        print("- Video propagation with SAM2")
        print("- Automatic segmentation")
        uvicorn.run(self.app, host=host, port=port)


# --- Ensure this is the last code in the file ---
if __name__ == "__main__":
    server = EnhancedAnnotationServer()
    import uvicorn
    print("Starting EnhancedAnnotationServer on http://0.0.0.0:8000")
    uvicorn.run(server.app, host="0.0.0.0", port=8000)
