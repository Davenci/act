import argparse


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build the decoded image/target cache before ACT training"
    )
    parser.add_argument(
        "--data",
        default="/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/train",
    )
    parser.add_argument(
        "--cache-root",
        default="/mnt/data/usr/yuanyh/cache/act_forklift_decoded",
    )
    parser.add_argument("--episodes", type=int, default=3487)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--frames-per-shard", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main():
    # Parse the command before loading training-only cache dependencies.
    args = parse_args()
    from forklift_cache import ForkliftSampleSource, create_sample_cache

    # Build the decoded cache from the configured split.
    source = ForkliftSampleSource(args.data, args.episodes, args.image_size)
    cache_args = argparse.Namespace(
        data=args.data,
        episodes=args.episodes,
        image_size=args.image_size,
        cache_root=args.cache_root,
        frames_per_shard=args.frames_per_shard,
        cache_build_workers=args.workers,
    )
    cache = create_sample_cache(source, cache_args)
    reader = cache.build()
    print(
        f"decoded cache ready: {cache.cache_dir} "
        f"frames={reader.num_frames} image_size={args.image_size}",
        flush=True,
    )


if __name__ == "__main__":
    main()
