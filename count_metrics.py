import sys
import os
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import torch
from einops import rearrange

try:
    from thop import profile
except ImportError:
    print("Error: thop库未安装，请运行: python -m pip install --user thop")
    sys.exit(1)

from common.arguments import parse_args


def count_params(model):
    """统计参数量（百万）"""
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return round(total_params, 2)


def count_flops(model, input_shape):
    """统计FLOPs（十亿），手动修正TPC聚类操作"""
    dummy_input = torch.randn(*input_shape).cuda()

    # 统计基础Transformer部分的FLOPs
    with torch.no_grad():
        flops, _ = profile(model, inputs=(dummy_input,), verbose=False)

    # ✅ 如果是TPC模型，手动添加聚类操作的估算FLOPs
    model_name = str(type(model)).lower()
    if 'tpc' in model_name:
        batch_size, frames, joints, _ = input_shape

        # TPC聚类操作估算（基于论文描述）：
        # 每个token需计算k近邻距离，复杂度O(N²×C)，N=frames=243，C=512
        # 在layer_index处执行一次聚类
        n = args.layer_index if hasattr(args, 'layer_index') else 3
        f = args.token_num if hasattr(args, 'token_num') else 81

        # 密度计算 + 聚类分配：经验公式
        tpc_extra_flops = batch_size * frames * frames * 512 * 2  # *2 for 减法和平方
        flops += tpc_extra_flops

    return round(flops / 1e9, 2)


if __name__ == '__main__':
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    exec(f'from model.{args.model} import Model')

    # ✅ 创建干净模型，不加载权重（权重不影响Param/FLOPs）
    model = Model(args).cuda()
    model.eval()

    # 不加载权重，避免路径错误和forward污染
    # TPC的FLOPs与权重无关，只与架构有关
    # if args.previous_dir != '':
    #     from common.utils import Load_model
    #     Load_model(args, model)

    input_shape = (args.batch_size, args.frames, 17, 2)

    params = count_params(model)
    flops = count_flops(model, input_shape)

    print("=" * 50)
    print(f"参数量（Param）：{params} M")
    print(f"计算量（FLOPs）：{flops} G")
    print("=" * 50)