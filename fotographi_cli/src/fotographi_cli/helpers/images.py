from pathlib import Path

import numpy as np

from .embed import embed_images


def find_images(path: str = "", indiv: bool = False) -> list[Path]:
    dir = Path.cwd()
    img_path = dir / path.lstrip("/")
    all_images = [f for f in img_path.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg") and f.is_file()]

    prev_index = next(dir.glob("index.npz"), None) # fetch existing index.npz

    if prev_index and not indiv: # check for file changes or +/- inside folder
        with np.load("index.npz") as data:
            old_images, old_vectors = data["images"], data["vectors"] # nparray of strings of posixpaths, Path() to convert back

            set_all = set(all_images)
            set_old = {Path(img) for img in old_images}

            diff = []
            added = list(set_all - set_old)
            removed = list(set_old - set_all)
            modified = [*added, *removed]
            
            all, old = [img for img in set_all if img not in modified], [img for img in set_old if img not in modified]
            new_all, new_old = dict(zip([img.name for img in all], all)), dict(zip([img.name for img in old], old))
            # print("DIFFERENCE", new_all, "\n", new_prev)
            for img_name in new_all:
                # for now, Path.stat
                # hashlib for better accuracy, slower
                new = new_all.get(img_name).stat()
                old = new_old.get(img_name).stat()
                # error: fetches current metadata
                # solution: store a new field: path.stats
                
                is_diff = (new.st_mtime != old.st_mtime) or (new.st_size != old.st_size)
                if is_diff: diff.append(new_all.get(img_name))

        print(added, removed, diff)
        new_vectors = [v[1] for v in embed_images([*added, *diff])] if (added or diff) else []
        img_to_v = dict(zip(old_images, old_vectors))
        np.savez(
            "index.npz",
            images=[str(r) for r in [
                    *old_images,
                    *added,
                ] if r not in [*removed, *diff]
            ],
            vectors=[
                *[v for img, v in img_to_v.items() if Path(img) not in [*removed, *diff]],
                # ^ old excluding removed & diff
                *new_vectors # added
            ]
        )
        if added: print(f"{len(added)} File(s) added.")
        if removed: print(f"{len(removed)} File(s) removed.")
        if diff: print(f"{len(diff)} File(s) modified.")

        return []
    return all_images