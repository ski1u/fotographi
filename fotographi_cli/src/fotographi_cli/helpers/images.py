import filecmp
from pathlib import Path

import numpy as np

from .embed import embed_images


def find_images(path: str = "", indiv: bool = False) -> list[Path]:
    dir = Path.cwd()
    img_path = dir / path.lstrip("/")
    all_images = [f for f in img_path.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg") and f.is_file()]

    prev_index = next(dir.glob("index.npz"), None) # fetch existing index.npz

    if prev_index and not indiv: # check for file changes or +/- inside folder
        res = []

        with np.load("index.npz") as data:
            images, old_vectors = data["images"], data["vectors"] # nparray of strings of posixpaths, Path() to convert back
            old_index = dict(zip(images, old_vectors))
            
            len_all = len(all_images)
            len_prev = len(images)
            lt, eq = len_all < len_prev, len_all == len_prev

            set_all = set(all_images)
            set_old = {Path(img) for img in images}

            modified_res = list(set_all - set_old) if not lt else list(set_old - set_all) # if lt, deleted images here
            # print(set_all, "\n", set_prev)

            # check for +/-
            if not lt: res += modified_res
            elif lt: res += [img for img in all_images if img not in modified_res]
            # print("MODIFIED", modified_res)

            # check if same/modified, new_all == new_prev
            all, old = [img for img in set_all if img not in modified_res], [img for img in set_old if img not in modified_res]
            new_all, new_old = dict(zip([img.name for img in all], all)), dict(zip([img.name for img in old], old))
            # print("DIFFERENCE", new_all, "\n", new_prev)
            # print(lt, [vectors[i] for i in range(len(vectors)) if images[i] not in new_prev])
            for img_name in new_all:
                new = new_all.get(img_name)
                diff = not filecmp.cmp(str(new), str(new_old.get(img_name)), shallow=False) # not file.cmp() = file difference

                if diff: res.append(new)
            print("RES", res, "\n", modified_res)
        if lt:
            np.savez("index.npz", images=[str(r) for r in res], vectors=[vec for img, vec in old_index.items() if Path(img) not in modified_res])
            print("File(s) removed.")
        elif not eq and not lt:
            new_vectors = embed_images(res)
            old_images = [img for img in images if img not in res]

            np.savez("index.npz", images=[str(r) for r in [*old_images, *res]], vectors=[*old_vectors, *[v[1] for v in new_vectors]])
            print("File(s) added.")
        else: return res # only runs if eq
        return []
    return all_images

# speculations: vectors aren't correctly corresponding to the right image after an image is removed and index
# therefore it marks the files as "different", when it's not

# errors: after "file added", index again with no changes >
# a bunch of random files are included onto res, and eq == True, embedded and indexed

# error most likely stems from the "files added" indexing. incorrect images corresponding to vectors