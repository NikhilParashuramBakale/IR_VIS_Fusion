"""
Fusion Quality Evaluation Metrics
Measures: EN, MI, SSIM, Q_AB/F, Spatial Frequency

Usage:
    from fusion_metrics import evaluate_fusion
    results = evaluate_fusion(fused_path, vis_path, ir_path)
    print(results)
"""

import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
import warnings
warnings.filterwarnings("ignore")


# ============================================================================
# 1. ENTROPY (EN)
# ============================================================================

def calculate_entropy(image):
    """
    Calculate Shannon entropy (information content)
    
    Formula: H = -Σ p(i) * log2(p(i))
    where p(i) is probability of intensity value i
    
    Higher is better (more information)
    Range: 0-8 (for 8-bit images)
    """
    # Convert to uint8 if float
    if image.dtype == np.float32 or image.dtype == np.float64:
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
    
    # Calculate histogram (normalized)
    hist = cv2.calcHist([image], [0], None, [256], [0, 256])
    hist = hist.flatten() / hist.sum()
    
    # Remove zero probabilities
    hist = hist[hist > 0]
    
    # Calculate entropy
    entropy = -np.sum(hist * np.log2(hist))
    
    return entropy


# ============================================================================
# 2. MUTUAL INFORMATION (MI)
# ============================================================================

def calculate_mutual_information(image_fused, image_source):
    """
    Calculate mutual information between fused and source image
    
    MI = H(fused) + H(source) - H(fused, source)
    where H is entropy, H(,) is joint entropy
    
    Higher is better (more information transferred)
    """
    # Convert to uint8
    if image_fused.dtype == np.float32 or image_fused.dtype == np.float64:
        fused = np.clip(image_fused * 255, 0, 255).astype(np.uint8)
        source = np.clip(image_source * 255, 0, 255).astype(np.uint8)
    else:
        fused = image_fused.copy()
        source = image_source.copy()
    
    # Calculate joint histogram (256x256)
    joint_hist, _, _ = np.histogram2d(fused.flatten(), source.flatten(), 
                                       bins=256, range=[[0,256], [0,256]])
    
    joint_hist = joint_hist / joint_hist.sum()
    
    # Calculate marginal histograms
    hist_fused = joint_hist.sum(axis=1)
    hist_source = joint_hist.sum(axis=0)
    
    # Remove zeros
    joint_hist = joint_hist[joint_hist > 0]
    hist_fused = hist_fused[hist_fused > 0]
    hist_source = hist_source[hist_source > 0]
    
    # Calculate entropies
    H_fused = -np.sum(hist_fused * np.log2(hist_fused))
    H_source = -np.sum(hist_source * np.log2(hist_source))
    H_joint = -np.sum(joint_hist * np.log2(joint_hist))
    
    # Mutual information
    mi = H_fused + H_source - H_joint
    
    return mi


# ============================================================================
# 3. SSIM (Structural Similarity)
# ============================================================================

def calculate_ssim(image_fused, image_source):
    """
    Calculate SSIM against source image (averaged across both sources)
    
    SSIM measures structural similarity between two images
    Higher is better (more structure preserved)
    Range: 0-1 (1 = identical)
    """
    # Handle 3D single-channel images (H, W, 1) → squeeze to 2D (H, W)
    if image_fused.ndim == 3 and image_fused.shape[2] == 1:
        image_fused = np.squeeze(image_fused, axis=2)
    if image_source.ndim == 3 and image_source.shape[2] == 1:
        image_source = np.squeeze(image_source, axis=2)
    
    # Convert to float in [0,1]
    if image_fused.dtype == np.uint8:
        fused = image_fused.astype(np.float32) / 255.0
        source = image_source.astype(np.float32) / 255.0
    else:
        fused = image_fused.copy()
        source = image_source.copy()
    
    # Calculate SSIM with dynamic win_size based on image dimensions
    min_dim = min(fused.shape[0], fused.shape[1], source.shape[0], source.shape[1])
    win_size = max(5, min(11, (min_dim // 2) * 2 + 1))  # Ensure odd
    
    ssim_val, _ = ssim(fused, source, full=True, data_range=1.0, win_size=win_size)
    
    return ssim_val


# ============================================================================
# 4. SPATIAL FREQUENCY (SF)
# ============================================================================

def calculate_spatial_frequency(image):
    """
    Calculate spatial frequency (overall activity/clarity)
    
    SF = sqrt(RF^2 + CF^2)
    where RF is row frequency, CF is column frequency
    
    Higher is better (sharper image)
    """
    # Convert to float
    if image.dtype == np.uint8:
        img = image.astype(np.float32)
    else:
        img = image.copy()
    
    # Calculate row frequency (horizontal gradients)
    row_diff = np.diff(img, axis=1)
    rf = np.sqrt(np.mean(row_diff**2))
    
    # Calculate column frequency (vertical gradients)
    col_diff = np.diff(img, axis=0)
    cf = np.sqrt(np.mean(col_diff**2))
    
    # Spatial frequency
    sf = np.sqrt(rf**2 + cf**2)
    
    return sf


# ============================================================================
# 5. Q_AB/F (Edge Preservation)
# ============================================================================

def calculate_qabf(fused, vis, ir):
    """
    Calculate Q_AB/F - Gradient-based fusion performance metric
    
    Measures how well edge information from both source images
    is preserved in the fused image
    
    Higher is better (0-1 scale, 1 = perfect edge preservation)
    
    Based on: Xydeas and Petrovic (2000)
    """
    # Convert to float32
    if fused.dtype == np.uint8:
        fused = fused.astype(np.float32) / 255.0
        vis = vis.astype(np.float32) / 255.0
        ir = ir.astype(np.float32) / 255.0
    else:
        fused = fused.copy()
        vis = vis.copy()
        ir = ir.copy()
    
    # Parameters (from original paper)
    Tg = 0.9994  # Edge magnitude threshold
    Ta = 0.9879  # Edge orientation threshold
    kg = -15     # Magnitude sigmoid slope
    ka = -22     # Orientation sigmoid slope
    sigma_g = 0.5  # Magnitude width
    sigma_a = 0.8  # Orientation width
    
    def get_edge_info(img):
        """Extract edge magnitude and orientation using Sobel"""
        # Sobel gradients
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        
        # Edge magnitude
        g = np.sqrt(gx**2 + gy**2)
        
        # Edge orientation (0 to π)
        a = np.arctan2(gy, gx)
        a[a < 0] += np.pi
        
        return g, a
    
    # Get edge info for all images
    g_f, a_f = get_edge_info(fused)
    g_v, a_v = get_edge_info(vis)
    g_i, a_i = get_edge_info(ir)
    
    # Edge preservation factors
    def edge_preservation(g_f, a_f, g_s, a_s):
        """Calculate edge preservation between fused and source"""
        # Magnitude preservation
        g_map = np.zeros_like(g_f)
        mask = (g_f > Tg) & (g_s > Tg)
        if np.any(mask):
            g_ratio = np.minimum(g_f[mask] / g_s[mask], g_s[mask] / g_f[mask])
            g_map[mask] = 1 / (1 + np.exp(kg * (g_ratio - sigma_g)))
        
        # Orientation preservation
        a_map = np.zeros_like(a_f)
        if np.any(mask):
            a_diff = np.abs(a_f[mask] - a_s[mask])
            a_diff = np.minimum(a_diff, np.pi - a_diff)
            a_map[mask] = 1 / (1 + np.exp(ka * (a_diff - sigma_a)))
        
        # Combined edge preservation
        Q = g_map * a_map
        
        # Weight by source edge strength
        weights = g_s / (g_s.max() + 1e-8)
        
        return np.sum(Q * weights) / (np.sum(weights) + 1e-8)
    
    # Calculate Q_AB and Q_AF
    Q_vis = edge_preservation(g_f, a_f, g_v, a_v)
    Q_ir = edge_preservation(g_f, a_f, g_i, a_i)
    
    # Weighted average (using source edge strengths)
    w_v = g_v.sum()
    w_i = g_i.sum()
    total_weight = w_v + w_i + 1e-8
    
    Q_abf = (w_v * Q_vis + w_i * Q_ir) / total_weight
    
    return Q_abf


# ============================================================================
# 6. MAIN EVALUATION FUNCTION (COMPLETE)
# ============================================================================

def evaluate_fusion(fused_path, vis_path, ir_path, verbose=True, vis_is_rgb=True):
    """
    Evaluate fused image quality using multiple metrics
    
    Args:
        fused_path: Path to fused image (grayscale)
        vis_path: Path to visible source image (RGB or grayscale)
        ir_path: Path to IR source image (grayscale)
        verbose: Print results
        vis_is_rgb: Set to True if visible image is RGB (will convert to grayscale)
    
    Returns:
        Dictionary with all metrics
    """
    # Load fused image (must be grayscale)
    fused = cv2.imread(fused_path, cv2.IMREAD_GRAYSCALE)
    if fused is None:
        raise FileNotFoundError(f"Cannot load fused image: {fused_path}")
    
    # Load IR image (grayscale)
    ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
    if ir is None:
        raise FileNotFoundError(f"Cannot load IR image: {ir_path}")
    
    # Load visible image with explicit grayscale conversion if needed
    if vis_is_rgb:
        # Load as RGB then convert to grayscale manually
        vis_rgb = cv2.imread(vis_path, cv2.IMREAD_COLOR)
        if vis_rgb is None:
            raise FileNotFoundError(f"Cannot load visible image: {vis_path}")
        vis = cv2.cvtColor(vis_rgb, cv2.COLOR_BGR2GRAY)
    else:
        # Load as grayscale directly
        vis = cv2.imread(vis_path, cv2.IMREAD_GRAYSCALE)
        if vis is None:
            raise FileNotFoundError(f"Cannot load visible image: {vis_path}")
    
    # Resize to same dimensions if needed
    if fused.shape != vis.shape:
        print(f"  Resizing: fused {fused.shape} vs vis {vis.shape}")
        vis = cv2.resize(vis, (fused.shape[1], fused.shape[0]))
        ir = cv2.resize(ir, (fused.shape[1], fused.shape[0]))
    
    # Convert to float for consistent processing
    fused_float = fused.astype(np.float32) / 255.0
    vis_float = vis.astype(np.float32) / 255.0
    ir_float = ir.astype(np.float32) / 255.0
    
    # Calculate metrics
    results = {}
    
    # 1. Entropy
    results['Entropy'] = calculate_entropy(fused)
    
    # 2. Mutual Information (averaged over both sources)
    mi_vis = calculate_mutual_information(fused_float, vis_float)
    mi_ir = calculate_mutual_information(fused_float, ir_float)
    results['Mutual_Information'] = (mi_vis + mi_ir) / 2
    results['MI_Visible'] = mi_vis
    results['MI_IR'] = mi_ir
    
    # 3. SSIM (averaged over both sources)
    ssim_vis = calculate_ssim(fused_float, vis_float)
    ssim_ir = calculate_ssim(fused_float, ir_float)
    results['SSIM'] = (ssim_vis + ssim_ir) / 2
    results['SSIM_Visible'] = ssim_vis
    results['SSIM_IR'] = ssim_ir
    
    # 4. Spatial Frequency
    results['Spatial_Frequency'] = calculate_spatial_frequency(fused)
    
    # 5. Q_AB/F (Edge preservation)
    results['Q_AB_F'] = calculate_qabf(fused_float, vis_float, ir_float)
    
    # Also calculate for source images (baseline)
    results['Entropy_Visible'] = calculate_entropy(vis)
    results['Entropy_IR'] = calculate_entropy(ir)
    results['Spatial_Frequency_Visible'] = calculate_spatial_frequency(vis)
    results['Spatial_Frequency_IR'] = calculate_spatial_frequency(ir)
    
    if verbose:
        print("\n" + "="*60)
        print("FUSION QUALITY EVALUATION RESULTS")
        print("="*60)
        print(f"\n📊 Information Metrics:")
        print(f"  Entropy (Fused):        {results['Entropy']:.4f}")
        print(f"  Entropy (Visible):      {results['Entropy_Visible']:.4f}")
        print(f"  Entropy (IR):           {results['Entropy_IR']:.4f}")
        print(f"  Mutual Information:     {results['Mutual_Information']:.4f}")
        print(f"    - From Visible:       {results['MI_Visible']:.4f}")
        print(f"    - From IR:            {results['MI_IR']:.4f}")
        
        print(f"\n🏗️ Structural Metrics:")
        print(f"  SSIM (Average):         {results['SSIM']:.4f}")
        print(f"    - vs Visible:         {results['SSIM_Visible']:.4f}")
        print(f"    - vs IR:              {results['SSIM_IR']:.4f}")
        
        print(f"\n🔍 Edge & Sharpness Metrics:")
        print(f"  Q_AB/F (Edge Pres.):    {results['Q_AB_F']:.4f}")
        print(f"  Spatial Frequency:      {results['Spatial_Frequency']:.4f}")
        print(f"    - Visible SF:         {results['Spatial_Frequency_Visible']:.4f}")
        print(f"    - IR SF:              {results['Spatial_Frequency_IR']:.4f}")
        
        print("\n" + "="*60)
        
        # Quick interpretation
        print("\n📈 Quick Interpretation:")
        entropy_better = results['Entropy'] > max(results['Entropy_Visible'], results['Entropy_IR'])
        print(f"  {'✓' if entropy_better else '✗'} Entropy: {'Higher than both sources' if entropy_better else 'Not exceeding sources'}")
        print(f"  {'✓' if results['Q_AB_F'] > 0.5 else '✗'} Q_AB/F: {'Good edge preservation (>0.5)' if results['Q_AB_F'] > 0.5 else 'Moderate edge preservation'}")
        print(f"  {'✓' if results['SSIM'] > 0.6 else '✗'} SSIM: {'Good structural similarity (>0.6)' if results['SSIM'] > 0.6 else 'Moderate structural similarity'}")
        print("="*60 + "\n")
    
    return results


def batch_evaluate(fusion_results_dir, vis_dir, ir_dir, output_csv=None, vis_is_rgb=True):
    """
    Evaluate all fused images in a directory
    
    Args:
        fusion_results_dir: Directory containing fused images
        vis_dir: Directory containing visible source images
        ir_dir: Directory containing IR source images
        output_csv: Optional path to save CSV results
        vis_is_rgb: Set to True if visible images are RGB
    """
    import glob
    import pandas as pd
    
    # Find all fused images
    fused_files = glob.glob(os.path.join(fusion_results_dir, "*.png")) + \
                  glob.glob(os.path.join(fusion_results_dir, "*.jpg"))
    
    results_list = []
    
    for fused_path in fused_files:
        base_name = os.path.basename(fused_path)
        # Find corresponding source images (assuming naming convention)
        vis_path = os.path.join(vis_dir, base_name)
        ir_path = os.path.join(ir_dir, base_name)
        
        if not os.path.exists(vis_path) or not os.path.exists(ir_path):
            print(f"Skipping {base_name}: source images not found")
            continue
        
        try:
            results = evaluate_fusion(fused_path, vis_path, ir_path, verbose=False, vis_is_rgb=vis_is_rgb)
            results['Image'] = base_name
            results_list.append(results)
            print(f"✓ Evaluated: {base_name}")
        except Exception as e:
            print(f"✗ Failed: {base_name} - {e}")
    
    # Create DataFrame
    df = pd.DataFrame(results_list)
    
    if output_csv:
        df.to_csv(output_csv, index=False)
        print(f"\n✓ Results saved to: {output_csv}")
    
    # Print summary
    if len(df) > 0:
        print("\n" + "="*60)
        print("BATCH EVALUATION SUMMARY")
        print("="*60)
        print(f"  Total images: {len(df)}")
        print(f"\n  Average Metrics:")
        for metric in ['Entropy', 'Mutual_Information', 'SSIM', 'Q_AB_F', 'Spatial_Frequency']:
            if metric in df.columns:
                print(f"    {metric:25s}: {df[metric].mean():.4f} ± {df[metric].std():.4f}")
        print("="*60)
    
    return df


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fusion Quality Evaluation")
    parser.add_argument("--fused", required=True, help="Path to fused image")
    parser.add_argument("--vis", required=True, help="Path to visible source image")
    parser.add_argument("--ir", required=True, help="Path to IR source image")
    parser.add_argument("--vis_gray", action="store_true", help="Set if visible image is already grayscale")
    parser.add_argument("--batch_dir", help="Directory for batch evaluation")
    parser.add_argument("--vis_dir", help="Visible directory for batch eval")
    parser.add_argument("--ir_dir", help="IR directory for batch eval")
    parser.add_argument("--output_csv", help="Output CSV for batch results")
    
    args = parser.parse_args()
    
    vis_is_rgb = not args.vis_gray  # If not --vis_gray, assume RGB
    
    if args.batch_dir:
        # Batch evaluation mode
        if not args.vis_dir or not args.ir_dir:
            print("Error: --batch_dir requires --vis_dir and --ir_dir")
        else:
            batch_evaluate(args.batch_dir, args.vis_dir, args.ir_dir, args.output_csv, vis_is_rgb=vis_is_rgb)
    else:
        # Single image evaluation
        evaluate_fusion(args.fused, args.vis, args.ir, vis_is_rgb=vis_is_rgb)