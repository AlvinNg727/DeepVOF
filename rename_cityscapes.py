import argparse
import os
import sys


def rename_cityscapes(folder: str, dry_run: bool = False) -> None:
    if not os.path.isdir(folder):
        print(f"Error: '{folder}' is not a valid directory.")
        sys.exit(1)

    # Collect image files matching the Cityscapes naming pattern
    extensions = {".png", ".jpg", ".jpeg"}
    files = sorted(
        f
        for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in extensions and "leftImg8bit" in f
    )

    if not files:
        print("No matching Cityscapes image files found.")
        return

    print(f"Found {len(files)} file(s) in '{folder}'")
    if dry_run:
        print("DRY RUN — no files will be renamed.\n")

    pad_width = max(6, len(str(len(files) - 1)))  # at least 6 digits (000000)

    for idx, filename in enumerate(files):
        ext = os.path.splitext(filename)[1].lower()
        new_name = f"{str(idx).zfill(pad_width)}{ext}"
        src = os.path.join(folder, filename)
        dst = os.path.join(folder, new_name)

        if src == dst:
            print(f"  [SKIP]   {filename}  (already correctly named)")
            continue

        print(f"  {'[DRY]' if dry_run else '[RENAME]'}  {filename}  →  {new_name}")

        if not dry_run:
            if os.path.exists(dst):
                print(
                    f"  [ERROR]  Target '{new_name}' already exists! Skipping to avoid overwrite."
                )
                continue
            os.rename(src, dst)

    print(f"\n{'Dry run complete.' if dry_run else 'Done.'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Rename Cityscapes leftImg8bit sequences to 000000.png, 000001.png, ..."
    )
    parser.add_argument("folder", help="Path to the folder containing the images")
    parser.add_argument(
        "--dry-run",
        "-n",
        action="store_true",
        help="Preview renames without making any changes",
    )
    args = parser.parse_args()
    rename_cityscapes(args.folder, dry_run=args.dry_run)
