"""对比引擎 latent 与 ComfyUI oracle latent（行空间）。

oracle: comfy_out/*_lat.pt，parts = [video (1,24,T,H,W), audio (1,32,2,T)]
ours:   reports/*_latents.pt，video_rows [rows,96]（patchify 顺序）、audio_rows [ch*T,32]
"""

import sys

import torch


def unpack_video(v):
    T, H, W = v.shape[2:]
    x = v.reshape(1, 24, T, 1, H // 2, 2, W // 2, 2).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(-1, 96)


def main(oracle_pt, ours_pt):
    o = torch.load(oracle_pt, map_location="cpu")
    ov, oa = o["part0"].float(), o["part1"].float()
    ours = torch.load(ours_pt, map_location="cpu")
    orows = unpack_video(ov)
    arows = oa[0].permute(1, 2, 0).reshape(-1, 32)
    vrows = ours["video_rows"].float()
    vours_a = ours["audio_rows"].float()

    print(f"video rows {tuple(orows.shape)} vs {tuple(vrows.shape)}; "
          f"audio {tuple(arows.shape)} vs {tuple(vours_a.shape)}")
    cos_v = torch.nn.functional.cosine_similarity(orows, vrows, dim=1)
    cos_a = torch.nn.functional.cosine_similarity(arows, vours_a, dim=1)
    print(f"video row cos mean {cos_v.mean():.3f} median {cos_v.median():.3f}")
    print(f"audio row cos mean {cos_a.mean():.3f} median {cos_a.median():.3f}")
    print(f"std: oracle video {orows.std():.3f} ours {vrows.std():.3f} | "
          f"oracle audio {arows.std():.3f} ours {vours_a.std():.3f}")

    # 置换分析：取 40 个 oracle 行，找最近邻 ours 行，观察是否为规则置换
    idx = torch.randperm(orows.shape[0])[:40]
    dist = torch.cdist(orows[idx], vrows)
    nn = dist.argmin(dim=1)
    print("oracle row -> nearest ours row:", nn[:12].tolist())
    same = (nn == idx).float().mean().item()
    print(f"自己是最佳匹配的比例: {same:.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
