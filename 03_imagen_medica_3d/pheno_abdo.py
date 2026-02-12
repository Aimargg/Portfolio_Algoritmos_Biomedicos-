import SimpleITK as sitk
import numpy as np
import upna_elastix as ue
from pathlib import Path
import time
import os
import glob
import matplotlib.pyplot as plt
from skimage.morphology import convex_hull_image


BASE_PATH = Path("C:/Users/jaime/OneDrive/Escritorio/QUINTO_UPNA/AIM/TRABAJOFINAL/database/")
ELASTIX_PATH = Path("C:/Users/jaime/OneDrive/Escritorio/QUINTO_UPNA/AIM/TRABAJOFINAL/elastix-5.1.0/")


def resample_to_reference(image, reference):
    return sitk.Resample(image, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, image.GetPixelID())

def refine_mask_with_gac(mask, feature_image):
    mask = sitk.Cast(mask > 0, sitk.sitkUInt8)
    initial_ls = sitk.SignedMaurerDistanceMap(mask, True, True, False)
    initial_ls = sitk.Cast(initial_ls, sitk.sitkFloat32)
    feature_image = sitk.Cast(feature_image, sitk.sitkFloat32)
    
    gac = sitk.GeodesicActiveContourLevelSetImageFilter()
    gac.SetPropagationScaling(1.0)
    gac.SetCurvatureScaling(0.2)
    gac.SetAdvectionScaling(4.0)
    gac.SetMaximumRMSError(0.0005)
    gac.SetNumberOfIterations(10)
    
    mask_gac = gac.Execute(initial_ls, feature_image) > 0
    mask_gac = sitk.Cast(mask_gac, sitk.sitkUInt8)
    mask_gac.CopyInformation(mask)
    return mask_gac

def compute_dice(pred_path, gt_path):
    """Calcula Dice para VAT (1) y SAT (2) de forma robusta."""
    if not os.path.exists(gt_path):
        return 0.0, 0.0
        
    try:
        pred_img = sitk.ReadImage(str(pred_path), sitk.sitkUInt8)
        gt_img = sitk.ReadImage(str(gt_path), sitk.sitkUInt8)
       
        if pred_img.GetDimension() == 3: pred_img = pred_img[:, :, 0]
        if gt_img.GetDimension() == 3: gt_img = gt_img[:, :, 0]
        
        pred_img = sitk.Resample(pred_img, gt_img, sitk.Transform(), sitk.sitkNearestNeighbor)
        
        overlap = sitk.LabelOverlapMeasuresImageFilter()
        overlap.Execute(gt_img, pred_img)
        d_vat = overlap.GetDiceCoefficient(1)
        d_sat = overlap.GetDiceCoefficient(2)
        return d_vat, d_sat
    except Exception as e:
        print(f"Error calculando Dice: {e}")
        return 0.0, 0.0


def quant_ff(user_folder, output_dir, params):
    elastix_path = params.get('elastix_path')
    if not elastix_path:
        raise ValueError("Falta 'elastix_path' en params")



    fix_image = sitk.ReadImage(str(user_folder / 't1_opp.nrrd'), sitk.sitkFloat32)
    mov_image = sitk.ReadImage(str(user_folder / 'q_Eco2.nrrd'), sitk.sitkFloat32)
    FF_image = sitk.ReadImage(str(user_folder / 'q_FF.nrrd'), sitk.sitkFloat32)
    liver_mask = sitk.ReadImage(str(user_folder / 't1_liver.seg.nrrd'), sitk.sitkUInt8)


    my_reg = ue.RegistrationTask()
    my_reg.set_exe_path(str(elastix_path))
    my_reg.cleanQ = True
    my_reg.set_params_path(os.path.join(str(elastix_path), 'aim_transforms_params/'))
    my_reg.set_list_params(['AIM_25_26_Parameters_BSpline.txt'])
    my_reg.set_fixed_image(fix_image)
    my_reg.set_moving_image(mov_image)
    q_Eco2_reg, non_rigid_trans = my_reg.execute()

    q_Eco2_reg_path = os.path.join(output_dir, "q_Eco2_reg.nrrd")
    sitk.WriteImage(q_Eco2_reg, q_Eco2_reg_path)


    q_to_t1_transform_path = os.path.join(output_dir, "q_to_t1_transform.txt")
    with open(q_to_t1_transform_path, "w") as f:
        for t in non_rigid_trans:
            f.write(str(t) + "\n")

    my_trans = ue.TransformationTask()
    my_trans.set_exe_path(str(elastix_path))
    my_trans.cleanQ = True
    my_trans.set_input_image(FF_image)
    my_trans.set_list_params(non_rigid_trans)
    my_trans.set_segmentationQ(False)
    q_FF_reg = my_trans.execute() / 10.0


    q_FF_reg_path = os.path.join(output_dir, "q_FF_reg.nrrd")
    sitk.WriteImage(q_FF_reg, q_FF_reg_path)

    ff_filt = sitk.MedianImageFilter().Execute(q_FF_reg)
    anis_filt = sitk.CurvatureAnisotropicDiffusionImageFilter()
    anis_filt.SetNumberOfIterations(1)
    ff_filt = anis_filt.Execute(ff_filt)

    liver_resampled = resample_to_reference(liver_mask, fix_image)
    mask_gac = refine_mask_with_gac(liver_resampled, fix_image)


    ff_array = sitk.GetArrayFromImage(ff_filt)
    mask_array = sitk.GetArrayFromImage(mask_gac)


    final_mask = sitk.GetImageFromArray(
        ((mask_array > 0) & (ff_array <= 50)).astype(np.uint8)
    )
    final_mask.CopyInformation(mask_gac)

    stats_filter = sitk.LabelStatisticsImageFilter()
    stats_filter.Execute(ff_filt, final_mask)
    
    label_id = 1 
    if stats_filter.HasLabel(label_id):
        ff_mean = stats_filter.GetMean(label_id)
        ff_median = stats_filter.GetMedian(label_id)
        ff_std = stats_filter.GetSigma(label_id)
    else:
        ff_mean = 0.0; ff_median = 0.0; ff_std = 0.0

    return {
        'FF_mean': float(ff_mean),
        'FF_median': float(ff_median),
        'FF_std': float(ff_std),
    }

def segmentacion_modelo_final(w_path, f_path, output_dir, pid):
    img_W = sitk.ReadImage(w_path, sitk.sitkFloat32)
    img_F = sitk.ReadImage(f_path, sitk.sitkFloat32)
    if img_W.GetDimension() == 3: img_W = img_W[:, :, 0]
    if img_F.GetDimension() == 3: img_F = img_F[:, :, 0]

    otsu = sitk.OtsuThresholdImageFilter()
    otsu.SetInsideValue(0); otsu.SetOutsideValue(1)
    mask_fat = otsu.Execute(img_F)
    mask_musc = otsu.Execute(img_W)
    spacing = img_W.GetSpacing()
    k_close = [int(3.0 / spacing[0]), int(3.0 / spacing[1])]
    mask_musc = sitk.BinaryMorphologicalClosing(mask_musc, k_close)
    k_skin = [int(4.5 / spacing[0]), int(4.5 / spacing[1])]
    mask_eroded = sitk.BinaryErode(mask_musc, k_skin)
    arr_muscle = sitk.GetArrayFromImage(mask_eroded)
    
    if np.any(arr_muscle):
        try: arr_hull = convex_hull_image(arr_muscle).astype(np.uint8)
        except: arr_hull = arr_muscle
    else: arr_hull = arr_muscle
        
    mask_hull = sitk.GetImageFromArray(arr_hull)
    mask_hull.CopyInformation(img_W)
    mask_hull = sitk.Cast(mask_hull, sitk.sitkUInt8)
    k_erode = [int(2.0 / spacing[0]), int(2.0 / spacing[1])]
    mask_cavity = sitk.BinaryErode(mask_hull, k_erode)
    mask_vat = sitk.BinaryMorphologicalOpening(mask_fat * mask_cavity, [1, 1])
    mask_sat = sitk.BinaryMorphologicalOpening(mask_fat - mask_vat, [1, 1])
    labelmap = mask_vat + (mask_sat * 2)
    labelmap.CopyInformation(img_W)
    
    out_nrrd = os.path.join(output_dir, f"{pid}_slice_L3_labelmap_out.nrrd")
    sitk.WriteImage(labelmap, out_nrrd, True)
    
    out_png = os.path.join(output_dir, f"{pid}_overlay_L3.png")
    arr_bg = sitk.GetArrayFromImage(img_F)
    arr_res = sitk.GetArrayFromImage(labelmap)
    fig = plt.figure(figsize=(5, 5), dpi=80)
    ax = plt.Axes(fig, [0., 0., 1., 1.])
    ax.set_axis_off(); fig.add_axes(ax)
    ax.imshow(arr_bg, cmap='gray', aspect='auto')
    if np.any(arr_res == 1): ax.contour(arr_res == 1, colors='red', linewidths=1.5)
    if np.any(arr_res == 2): ax.contour(arr_res == 2, colors='yellow', linewidths=1.5)
    plt.savefig(out_png, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(labelmap)
    vat_area = stats.GetPhysicalSize(1)/100.0 if stats.HasLabel(1) else 0.0
    sat_area = stats.GetPhysicalSize(2)/100.0 if stats.HasLabel(2) else 0.0
    return vat_area, sat_area, out_nrrd, out_png

def quant_case(input_path, params=None):
    if params is None: params = {}
    start_time = time.time()
    output_dir = str(input_path) 
    pid = Path(input_path).name

    
    ff_results = quant_ff(input_path, output_dir, params)

    
    w_path = os.path.join(input_path, "slice_L3_W.nrrd")
    f_path = os.path.join(input_path, "slice_L3_F.nrrd")
    vat_area, sat_area, labelmap_path, overlay_path = segmentacion_modelo_final(w_path, f_path, output_dir, pid)

    gt_path = os.path.join(input_path, "slice_L3_labelmap_GT.nrrd")
    dice_vat, dice_sat = compute_dice(labelmap_path, gt_path)

    elapsed = time.time() - start_time

    out_dict = {
        **ff_results,
        'VAT_area_cm2': vat_area,
        'SAT_area_cm2': sat_area,
        'Dice_VAT': dice_vat,   
        'Dice_SAT': dice_sat,   
        'slice_L3_labelmap_out': labelmap_path,
        'overlay_L3': overlay_path,
        'execution_time_s': elapsed
    }
    return out_dict


