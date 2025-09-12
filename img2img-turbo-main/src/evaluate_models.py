import os
import argparse
import numpy as np
import glob
import re
from PIL import Image
import torch
from torchvision import transforms
import torchvision.transforms.functional as F
import time
import lpips
from skimage.metrics import structural_similarity as ssim_skimage
from skimage.metrics import peak_signal_noise_ratio as psnr_skimage
import matplotlib.pyplot as plt
import pandas as pd

# 尝试导入必要的模块，并提供更友好的错误信息
try:
    from pix2pix_turbo import Pix2Pix_Turbo
    from image_prep import canny_from_pil
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保 pix2pix_turbo 和 image_prep 模块可用")


def calculate_psnr(img1, img2):
    """
    计算两幅图像之间的PSNR值

    参数:
    img1, img2: PIL Image对象或numpy数组

    返回:
    psnr_value: PSNR值(dB)
    """
    # 转换为numpy数组
    if isinstance(img1, Image.Image):
        img1 = np.array(img1).astype(np.float32) / 255.0
    if isinstance(img2, Image.Image):
        img2 = np.array(img2).astype(np.float32) / 255.0

    # 确保图像尺寸相同
    if img1.shape != img2.shape:
        # 调整尺寸
        img2 = np.array(Image.fromarray((img2 * 255).astype(np.uint8)).resize(
            (img1.shape[1], img1.shape[0]), Image.LANCZOS)).astype(np.float32) / 255.0

    # 计算PSNR
    return psnr_skimage(img1, img2, data_range=1.0)


def calculate_ssim(img1, img2):
    """
    计算两幅图像之间的SSIM值

    参数:
    img1, img2: PIL Image对象或numpy数组

    返回:
    ssim_value: SSIM值
    """
    # 转换为numpy数组
    if isinstance(img1, Image.Image):
        img1 = np.array(img1).astype(np.float32) / 255.0
    if isinstance(img2, Image.Image):
        img2 = np.array(img2).astype(np.float32) / 255.0

    # 确保图像尺寸相同
    if img1.shape != img2.shape:
        # 调整尺寸
        img2 = np.array(Image.fromarray((img2 * 255).astype(np.uint8)).resize(
            (img1.shape[1], img1.shape[0]), Image.LANCZOS)).astype(np.float32) / 255.0

    # 计算SSIM
    return ssim_skimage(img1, img2, channel_axis=2, data_range=1.0)


def calculate_lpips(model, img1, img2, use_fp16=False):
    """
    计算两幅图像之间的LPIPS值

    参数:
    model: LPIPS模型
    img1, img2: PIL Image对象
    use_fp16: 是否使用FP16精度

    返回:
    lpips_value: LPIPS值
    """
    # 转换为张量
    img1_tensor = F.to_tensor(img1).unsqueeze(0).cuda()
    img2_tensor = F.to_tensor(img2).unsqueeze(0).cuda()

    if use_fp16:
        img1_tensor = img1_tensor.half()
        img2_tensor = img2_tensor.half()

    # 将图像归一化到[-1, 1]范围以便LPIPS计算
    img1_tensor = (img1_tensor * 2) - 1
    img2_tensor = (img2_tensor * 2) - 1

    # 计算LPIPS
    return model(img1_tensor, img2_tensor).item()


def natural_sort_key(s):
    """
    自然排序键函数，用于正确排序模型文件
    """
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]


def evaluate_model(model_path, input_image, gt_image, prompt, use_fp16=False, lpips_model=None):
    """
    评估单个模型并返回指标

    参数:
    model_path: 模型路径
    input_image: 输入图像
    gt_image: 真实图像
    prompt: 提示文本
    use_fp16: 是否使用FP16精度
    lpips_model: LPIPS模型

    返回:
    metrics: 包含PSNR, SSIM, LPIPS和推理时间的字典
    """
    try:
        # 初始化模型
        model = Pix2Pix_Turbo(pretrained_path=model_path)
        model.set_eval()
        if use_fp16:
            model.half()

        # 确保输入图像是8的倍数
        new_width = input_image.width - input_image.width % 8
        new_height = input_image.height - input_image.height % 8
        input_img_resized = input_image.resize((new_width, new_height), Image.LANCZOS)

        # 转换图像
        with torch.no_grad():
            c_t = F.to_tensor(input_img_resized).unsqueeze(0).cuda()
            if use_fp16:
                c_t = c_t.half()

            start_time = time.time()
            output_image = model(c_t, prompt)
            inference_time = time.time() - start_time

            # 将模型输出从[-1,1]范围转换到[0,1]范围
            output_tensor = (output_image * 0.5 + 0.5).clamp(0, 1)
            output_pil = transforms.ToPILImage()(output_tensor[0].cpu())

        # 调整真实图像尺寸以匹配输出
        gt_resized = gt_image.resize((new_width, new_height), Image.LANCZOS)

        # 计算指标
        psnr_value = calculate_psnr(output_pil, gt_resized)
        ssim_value = calculate_ssim(output_pil, gt_resized)

        # 计算LPIPS
        if lpips_model is not None:
            lpips_value = calculate_lpips(lpips_model, output_pil, gt_resized, use_fp16)
        else:
            lpips_value = 0

        # 清理GPU内存
        del model, c_t, output_image, output_tensor
        torch.cuda.empty_cache()

        return {
            'psnr': psnr_value,
            'ssim': ssim_value,
            'lpips': lpips_value,
            'time': inference_time
        }

    except Exception as e:
        print(f"评估模型 {model_path} 时出错: {e}")
        return None


def plot_metrics(results, output_dir):
    """
    绘制指标图表并保存

    参数:
    results: 包含所有模型结果的字典
    output_dir: 输出目录
    """
    # 提取模型名称和指标
    model_names = list(results.keys())
    psnr_values = [results[name]['psnr'] for name in model_names]
    ssim_values = [results[name]['ssim'] for name in model_names]
    lpips_values = [results[name]['lpips'] for name in model_names]
    time_values = [results[name]['time'] for name in model_names]

    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('模型性能指标比较', fontsize=16)

    # PSNR图表
    axes[0, 0].plot(model_names, psnr_values, 'o-', color='blue')
    axes[0, 0].set_title('PSNR (dB)')
    axes[0, 0].set_xlabel('模型')
    axes[0, 0].set_ylabel('PSNR (dB)')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True)

    # SSIM图表
    axes[0, 1].plot(model_names, ssim_values, 'o-', color='green')
    axes[0, 1].set_title('SSIM')
    axes[0, 1].set_xlabel('模型')
    axes[0, 1].set_ylabel('SSIM')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(True)

    # LPIPS图表
    axes[1, 0].plot(model_names, lpips_values, 'o-', color='red')
    axes[1, 0].set_title('LPIPS')
    axes[1, 0].set_xlabel('模型')
    axes[1, 0].set_ylabel('LPIPS')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(True)

    # 推理时间图表
    axes[1, 1].plot(model_names, time_values, 'o-', color='purple')
    axes[1, 1].set_title('推理时间 (秒)')
    axes[1, 1].set_xlabel('模型')
    axes[1, 1].set_ylabel('时间 (秒)')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    plt.savefig(os.path.join(output_dir, 'metrics_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 保存数据到CSV文件
    df = pd.DataFrame.from_dict(results, orient='index')
    df.index.name = 'Model'
    df.to_csv(os.path.join(output_dir, 'metrics_results.csv'))

    print(f"图表已保存到: {os.path.join(output_dir, 'metrics_comparison.png')}")
    print(f"数据已保存到: {os.path.join(output_dir, 'metrics_results.csv')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_image', type=str, required=True, help='path to the input image')
    parser.add_argument('--gt_image', type=str, required=True, help='path to the ground truth image')
    parser.add_argument('--prompt', type=str, required=True, help='the prompt to be used')
    parser.add_argument('--model_dir', type=str, required=True, help='directory containing the model files')
    parser.add_argument('--model_prefix', type=str, default='model_', help='prefix of the model files')
    parser.add_argument('--output_dir', type=str, default='output', help='the directory to save the output')
    parser.add_argument('--use_fp16', action='store_true', help='Use Float16 precision for faster inference')
    parser.add_argument('--lpips_net', type=str, default='vgg', help='LPIPS network backbone (alex, vgg, or squeeze)')
    args = parser.parse_args()

    # 检查输入文件是否存在
    if not os.path.exists(args.input_image):
        print(f"错误: 输入图像不存在 {args.input_image}")
        exit(1)

    if not os.path.exists(args.gt_image):
        print(f"错误: 真实图像不存在 {args.gt_image}")
        exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载输入图像和真实图像
    try:
        input_image = Image.open(args.input_image).convert('RGB')
        gt_image = Image.open(args.gt_image).convert('RGB')
        print(f"输入图像已加载: {args.input_image}, 尺寸: {input_image.size}")
        print(f"真实图像已加载: {args.gt_image}, 尺寸: {gt_image.size}")
    except Exception as e:
        print(f"加载图像时出错: {e}")
        exit(1)

    # 初始化LPIPS模型
    try:
        lpips_model = lpips.LPIPS(net=args.lpips_net).cuda()
        if args.use_fp16:
            lpips_model.half()
        print(f"LPIPS模型已初始化 (使用 {args.lpips_net} 网络)")
    except Exception as e:
        print(f"初始化LPIPS模型时出错: {e}")
        lpips_model = None

    # 获取模型文件列表并按数字排序
    model_files = glob.glob(os.path.join(args.model_dir, f"{args.model_prefix}*.pkl"))
    if not model_files:
        print(f"在目录 {args.model_dir} 中未找到模型文件")
        exit(1)

    # 按数字排序模型文件
    model_files.sort(key=natural_sort_key)
    print(f"找到 {len(model_files)} 个模型文件")

    # 评估每个模型
    results = {}
    for model_file in model_files:
        model_name = os.path.basename(model_file).replace('.pkl', '')
        print(f"正在评估模型: {model_name}")

        metrics = evaluate_model(
            model_file,
            input_image,
            gt_image,
            args.prompt,
            args.use_fp16,
            lpips_model
        )

        if metrics is not None:
            results[model_name] = metrics
            print(f"  PSNR: {metrics['psnr']:.4f} dB, SSIM: {metrics['ssim']:.4f}, "
                  f"LPIPS: {metrics['lpips']:.4f}, 时间: {metrics['time']:.4f}秒")
        else:
            print(f"  评估模型 {model_name} 失败")

    # 绘制图表
    if results:
        plot_metrics(results, args.output_dir)
        print("所有模型评估完成")
    else:
        print("没有成功评估任何模型")