"""
Image Refinement Engine for OCR Readiness Assessment Platform.

Implements factor-specific image transformations, safety checks, and multi-factor
sequential refinement workflows.

Rules:
- Score < 20: Extremely poor quality, refinement disabled.
- Score 20 to 80: Refinement eligible.
- Score > 80: Quality already sufficient, refinement not needed.

Safety Validation (Mandatory):
- Target factor score improves by >= 0.5 points.
- No non-target factor score decreases by > 5.0 points.
- Overall OCR Readiness score strictly increases (> 0.0 points).
- Image retains structural integrity.
"""

from typing import Dict, Any, List, Tuple, Optional
import cv2
import numpy as np
from factors import run_all_factors, WEIGHTS, DISPLAY_NAMES


def is_eligible_for_refinement(score: float) -> Tuple[bool, str]:
    """
    Check refinement eligibility based on factor score.
    Returns: (is_eligible, reason_message)
    """
    if score < 20.0:
        return False, "Quality is extremely poor (score < 20). Rescanning or capturing a higher quality image is recommended."
    elif score > 80.0:
        return False, "Quality is already high (score > 80). Refinement is not needed."
    return True, "Eligible for refinement."


def refine_noise(img_bgr: np.ndarray, factor_score: float) -> np.ndarray:
    """
    Refine noise:
    Uses Bilateral Filtering or Fast Non-Local Means Denoising to smooth flat background
    while preserving sharp character edges.
    """
    if factor_score < 45.0:
        # Stronger noise
        return cv2.fastNlMeansDenoisingColored(img_bgr, None, h=7, hColor=7, templateWindowSize=7, searchWindowSize=21)
    else:
        # Moderate noise: bilateral filter preserves crisp text edges while smoothing background
        return cv2.bilateralFilter(img_bgr, d=7, sigmaColor=50, sigmaSpace=50)


def refine_resolution(img_bgr: np.ndarray, factor_score: float) -> np.ndarray:
    """
    Refine resolution:
    Applies high-quality bicubic/Lanczos super-resolution scaling followed by gentle unsharp
    masking to increase pixel density and character definition without falsely inventing details.
    """
    h, w = img_bgr.shape[:2]
    # Scale up proportionally to cross the MP threshold
    scale = 1.5 if (h * w) < 500_000 else 1.25
    new_w, new_h = int(w * scale), int(h * scale)
    upscaled = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    
    # Subtle sharpening to restore stroke boundaries after upscale
    blurred = cv2.GaussianBlur(upscaled, (0, 0), sigmaX=1.0)
    enhanced = cv2.addWeighted(upscaled, 1.2, blurred, -0.2, 0)
    return enhanced


def refine_blur(img_bgr: np.ndarray, factor_score: float) -> np.ndarray:
    """
    Refine blur:
    Applies edge-guided unsharp masking on the Luminance channel to elevate character sharpness
    while preserving contrast and keeping background noise low.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Mild bilateral on L channel to keep background smooth
    base_l = cv2.bilateralFilter(l, d=5, sigmaColor=20, sigmaSpace=20)
    blurred_l = cv2.GaussianBlur(base_l, (0, 0), sigmaX=1.2)
    # Unsharp mask
    sharp_l = cv2.addWeighted(base_l, 1.35, blurred_l, -0.35, 0)
    
    # Re-stretch to ensure 5th and 95th percentiles (contrast) do not shrink
    p5_orig, p95_orig = np.percentile(l, 5), np.percentile(l, 95)
    p5_new, p95_new = np.percentile(sharp_l, 5), np.percentile(sharp_l, 95)
    if (p95_new - p5_new) < (p95_orig - p5_orig) and (p95_new - p5_new) > 0:
        scale = (p95_orig - p5_orig) / (p95_new - p5_new)
        sharp_l = np.clip((sharp_l.astype(np.float32) - p5_new) * scale + p5_orig, 0, 255).astype(np.uint8)
        
    merged = cv2.merge((sharp_l, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def refine_contrast(img_bgr: np.ndarray, factor_score: float) -> np.ndarray:
    """
    Refine contrast:
    Uses CLAHE (Contrast Limited Adaptive Histogram Equalization) on the Luminance channel,
    or percentile-based dynamic range stretching to separate text from background cleanly.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L-channel
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def refine_stroke_width(img_bgr: np.ndarray, factor_score: float) -> np.ndarray:
    """
    Refine stroke width:
    Inspects whether strokes are overly thin or overly thick compared to the ideal 3px.
    Applies gentle morphological dilation or erosion to bring strokes closer to optimal width.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated_dist = cv2.dilate(dist, kernel_rect)
    skeleton_mask = (dist == dilated_dist) & (binary > 0)
    stroke_radii = dist[skeleton_mask]
    
    median_sw = float(np.median(stroke_radii)) * 2 if len(stroke_radii) > 0 else 3.0
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if median_sw < 2.5:
        # Strokes are too thin -> slightly darken / dilate dark ink (erode in grayscale or dilate inverted)
        return cv2.erode(img_bgr, kernel, iterations=1)
    elif median_sw > 4.5:
        # Strokes are too thick -> slightly lighten / erode dark ink (dilate in grayscale)
        return cv2.dilate(img_bgr, kernel, iterations=1)
    else:
        # Gentle unsharp mask to crisp the edges
        blurred = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=1.0)
        return np.clip(cv2.addWeighted(img_bgr, 1.3, blurred, -0.3, 0), 0, 255).astype(np.uint8)


def refine_text_density(img_bgr: np.ndarray, factor_score: float) -> np.ndarray:
    """
    Refine text density:
    Cleans background artifacts, removes marginal noise borders or uneven illumination
    that skew Otsu text density calculations.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Estimate background illumination using large morphological closing
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    
    # Division normalization to eliminate shading/gradients
    normalized = np.float32(gray) / (np.float32(background) + 1e-5)
    normalized = np.clip(normalized * 255, 0, 255).astype(np.uint8)
    
    return cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)


def refine_matra_continuity(img_bgr: np.ndarray, factor_score: float) -> np.ndarray:
    """
    Refine Matra Continuity:
    Specifically targets Hindi/Devanagari horizontal Shirorekha breaks and discontinuous matras.
    Applies horizontal directional closing and slight morphological bridge to connect fractured strokes.
    """
    # Convert to grayscale
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Horizontal morphological closing to bridge hairline fractures in Shirorekha
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
    closed = cv2.erode(gray, h_kernel, iterations=1)  # Darkens horizontal text lines
    
    # Blend gently with original so text doesn't become overly smeared
    blended = cv2.addWeighted(gray, 0.4, closed, 0.6, 0)
    return cv2.cvtColor(blended, cv2.COLOR_GRAY2BGR)


def refine_zone_integrity(img_bgr: np.ndarray, factor_score: float) -> np.ndarray:
    """
    Refine Zone Integrity:
    Devanagari characters occupy 3 vertical zones (upper matras, middle core, lower matras).
    Removes fragmented salt-and-pepper noise and sharpens stroke boundaries across zones.
    """
    # Morphological opening on ink to remove micro-speckle fragmentation
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Gentle median blur to eliminate disconnected 1-2px noise specks
    denoised = cv2.medianBlur(gray, 3)
    # Contrast stretch text edges
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(6, 6))
    enhanced = clahe.apply(denoised)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def refine_connected_component_stability(img_bgr: np.ndarray, factor_score: float) -> np.ndarray:
    """
    Refine CC Stability:
    Filters out irregular disconnected dust/specks (< 4px) and normalizes character component bounds
    so the coefficient of variation (CV) of component sizes stabilizes.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    
    # Identify tiny speckles (< 6px area) and remove them from binary mask
    cleaned_binary = binary.copy()
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 6:
            cleaned_binary[labels == i] = 0
            
    # Reconstruct grayscale by setting removed speckle regions to white background
    cleaned_gray = gray.copy()
    speckle_mask = (binary > 0) & (cleaned_binary == 0)
    cleaned_gray[speckle_mask] = 255
    
    # Smooth remaining character edges lightly
    smoothed = cv2.bilateralFilter(cleaned_gray, d=5, sigmaColor=35, sigmaSpace=35)
    return cv2.cvtColor(smoothed, cv2.COLOR_GRAY2BGR)


def refine_skew_penalty(img_bgr: np.ndarray, factor_score: float) -> np.ndarray:
    """
    Refine Skew Penalty:
    Detects the skew rotation angle using minAreaRect on foreground text coordinates
    and rotates the image back to 0 degrees with clean border replication.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 10:
        return img_bgr.copy()
        
    angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
    if angle < -45:
        angle = -(90 + angle)
    skew_deg = abs(angle)
    if skew_deg > 45:
        skew_deg = 90 - skew_deg
        
    # Only deskew if actual skew is detected (> 0.4 deg)
    if skew_deg < 0.4:
        return img_bgr.copy()
        
    # Determine direction of rotation
    rot_angle = angle if abs(angle) < 45 else (90 - abs(angle)) * (1 if angle < 0 else -1)
    
    (h, w) = img_bgr.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, rot_angle, 1.0)
    
    rotated = cv2.warpAffine(
        img_bgr, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


REFINEMENT_FUNCTIONS = {
    "noise_score": refine_noise,
    "resolution_score": refine_resolution,
    "blur_score": refine_blur,
    "contrast_score": refine_contrast,
    "stroke_width_score": refine_stroke_width,
    "text_density_score": refine_text_density,
    "matra_continuity_score": refine_matra_continuity,
    "zone_integrity_score": refine_zone_integrity,
    "connected_component_stability_score": refine_connected_component_stability,
    "skew_penalty_score": refine_skew_penalty,
}


def validate_safety(
    target_factor_key: Optional[str],
    before_scores: Dict[str, Any],
    after_scores: Dict[str, Any]
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Mandatory Safety Checks:
    1. Target factor improves by at least 0.5 points (if single factor specified).
    2. No non-target factor decreases by more than 5.0 points.
    3. The overall OCR Readiness Score strictly increases.
    
    Returns: (is_safe, reasons_list, details_dict)
    """
    reasons = []
    is_safe = True
    
    before_overall = float(before_scores.get("ocr_readiness_score", 0))
    after_overall = float(after_scores.get("ocr_readiness_score", 0))
    overall_diff = round(after_overall - before_overall, 2)
    
    # Check 1: Target factor improvement
    if target_factor_key and target_factor_key in before_scores and target_factor_key in after_scores:
        b_target = float(before_scores[target_factor_key].get("score", 0))
        a_target = float(after_scores[target_factor_key].get("score", 0))
        target_diff = round(a_target - b_target, 2)
        if target_diff < 0.5:
            is_safe = False
            reasons.append(
                f"Target factor '{DISPLAY_NAMES.get(target_factor_key, target_factor_key)}' did not improve sufficiently "
                f"(change: {target_diff:+.1f}, required >= +0.5)."
            )
    else:
        target_diff = None

    # Check 2: Non-target factor drop limit <= 5.0 points
    dropped_factors = []
    for k in DISPLAY_NAMES.keys():
        if target_factor_key and k == target_factor_key:
            continue
        b_score = float(before_scores.get(k, {}).get("score", 0))
        a_score = float(after_scores.get(k, {}).get("score", 0))
        diff = round(a_score - b_score, 2)
        if diff < -5.0:
            is_safe = False
            dropped_factors.append(f"{DISPLAY_NAMES.get(k, k)}: {diff:+.1f}")
            
    if dropped_factors:
        reasons.append(
            f"Non-target factor(s) dropped by more than 5.0 points: {', '.join(dropped_factors)}."
        )

    # Check 3: Strict overall OCR readiness score increase
    if overall_diff <= 0.0:
        is_safe = False
        reasons.append(
            f"Overall OCR Readiness did not strictly increase (change: {overall_diff:+.1f}, required > 0.0)."
        )

    details = {
        "is_safe": is_safe,
        "overall_diff": overall_diff,
        "target_diff": target_diff,
        "reasons": reasons,
    }
    return is_safe, reasons, details


def refine_single_factor(
    img_bgr: np.ndarray,
    factor_key: str,
    current_scores: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Runs refinement for a single factor with full safety checks and scoring recalculation.
    """
    if current_scores is None:
        current_scores = run_all_factors(img_bgr)
        
    factor_score = float(current_scores.get(factor_key, {}).get("score", 0))
    is_eligible, reason = is_eligible_for_refinement(factor_score)
    if not is_eligible:
        return {
            "success": False,
            "error": reason,
            "is_eligible": False,
            "original_img": img_bgr,
            "candidate_img": img_bgr,
            "before_scores": current_scores,
            "after_scores": current_scores,
            "safety_passed": False,
            "safety_details": {"reasons": [reason]},
        }
        
    refine_fn = REFINEMENT_FUNCTIONS.get(factor_key)
    if not refine_fn:
        return {
            "success": False,
            "error": f"No refinement transformation defined for {factor_key}.",
            "is_eligible": True,
            "original_img": img_bgr,
            "candidate_img": img_bgr,
            "before_scores": current_scores,
            "after_scores": current_scores,
            "safety_passed": False,
            "safety_details": {"reasons": ["Transformation not found."]},
        }
        
    candidate_img = refine_fn(img_bgr, factor_score)
    after_scores = run_all_factors(candidate_img)
    
    is_safe, reasons, details = validate_safety(factor_key, current_scores, after_scores)
    
    return {
        "success": is_safe,
        "is_eligible": True,
        "original_img": img_bgr,
        "candidate_img": candidate_img,
        "before_scores": current_scores,
        "after_scores": after_scores,
        "safety_passed": is_safe,
        "safety_details": details,
        "message": "Refinement accepted successfully." if is_safe else "No safe refinement was found for this factor.",
    }


def refine_multiple_factors(
    img_bgr: np.ndarray,
    factor_keys: List[str],
    initial_scores: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Multi-Factor Refinement Workflow:
    - Processes selected eligible factors in sequence.
    - Uses the currently accepted image as input for each subsequent step.
    - Recalculates all scores and enforces safety checks at each step.
    - Rejects unsafe steps without replacing the last accepted image.
    """
    current_img = img_bgr.copy()
    current_scores = initial_scores if initial_scores is not None else run_all_factors(current_img)
    
    step_history = []
    accepted_steps = []
    rejected_steps = []
    
    for factor_key in factor_keys:
        res = refine_single_factor(current_img, factor_key, current_scores)
        
        step_record = {
            "factor_key": factor_key,
            "factor_name": DISPLAY_NAMES.get(factor_key, factor_key),
            "safety_passed": res["safety_passed"],
            "safety_details": res["safety_details"],
            "before_score": float(res["before_scores"].get(factor_key, {}).get("score", 0)),
            "after_score": float(res["after_scores"].get(factor_key, {}).get("score", 0)),
            "before_overall": float(res["before_scores"].get("ocr_readiness_score", 0)),
            "after_overall": float(res["after_scores"].get("ocr_readiness_score", 0)),
            "message": res.get("message", res.get("error", "")),
        }
        
        if res["safety_passed"]:
            current_img = res["candidate_img"]
            current_scores = res["after_scores"]
            accepted_steps.append(factor_key)
            step_record["status"] = "ACCEPTED"
        else:
            rejected_steps.append(factor_key)
            step_record["status"] = "REJECTED"
            
        step_history.append(step_record)
        
    final_scores = current_scores
    overall_improved = float(final_scores["ocr_readiness_score"]) > float(
        (initial_scores or run_all_factors(img_bgr))["ocr_readiness_score"]
    )
    
    return {
        "original_img": img_bgr,
        "final_img": current_img,
        "initial_scores": initial_scores if initial_scores is not None else run_all_factors(img_bgr),
        "final_scores": final_scores,
        "step_history": step_history,
        "accepted_steps": accepted_steps,
        "rejected_steps": rejected_steps,
        "overall_improved": overall_improved,
        "any_accepted": len(accepted_steps) > 0,
    }
