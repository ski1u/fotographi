# fotographi

a tool where you can search your messy, unnamed photos/videos files using natural visual language and description.

problems:
- takes extremely long even on a folder with just images. wonder how itll go with videos or complex images
- query must be specific in order to have a higher score.
- corrupt files
- duplicate file names in different folders

questions & problems:
- is it really possible to evaluate my model? because its inputs are images and the images are unlabeled and are completely dependent on unique labels, it's hard to evaluate. however, it is easy to distinguish a label to an image as a human, but how about in a computer sense and evaluate the model and learn how to improve it?
- when it comes to high res photos, up to 4k or 6k, would it be better for the model to embed off of a compressed version of the high res photo to reduce model embedding time, or would it ruin the similarity scores? is it better to prioritize speed or accuarcy? how could i get the best of both worlds?
- having 2 extremely similar images, but different. how would the model succeed in ranking them based off of the user's query?
- is there a difference between having multiple tokenizer labels vs just one long tokenizer label
- for np.savez, it saves a .npz file in which it stores index embeddings. however, what is the ideal place for that .npz file? when should it be deleted? how much storage and memory would it take? and depending on where the index CLI is ran, how might the location of the .npz file be? how might .load find it?
- difference between saving it on the cpu vs. creating a .npz file? if .cpu.numpy stores it inside of the cpu memory, wouldnt that take storage FROM my operating system? and therefore, when should it be deleted, and how to prevent duplicates? should lru be in use?

potential implementations
- open_clip can translate audio. for videos, auditory language can semantically find videos corresponding to that natural language

functionality:
- index: open each photo and video frame > run it to an image encoder
- search: natural language > run it to a text encoder
-- comparison: compare both the text and image vectors and print the closest matches

## v0.1 (11/26/26)
open_clip model that translates between natural language and images, and scores by similarity
pathlib that can access across folders, directories, and filtering by images/videos

## v0.2
speed up embedding model & accuracy

### documentation:

#### v0.1
foto embed-images "white blossom trees with a bright blue background"

(photos inside of foto_examples)
9.jpg 0.2893904745578766 (>0.25, great match)
5.jpg 0.11952299624681473 (others <0.18, bad match)
6.jpg 0.06732656061649323
1.jpg 0.05616056174039841
2.jpg 0.051808085292577744
4.jpg 0.03995863348245621
3.jpg 0.016046030446887016
7.jpg 0.004562310874462128
8.jpg 0.001427292823791504

great score ONLY IF the model can differ one from multiple images

#### v0.2
foto embed-images "white blossom trees with a bright blue background"
time elapsed for each action:
- imports: 2.07s
- load model: 2.7s
- preprocessing: 2.35s
- encoding 0.26s
-- TOTAL: 7.38s

foto index "foto_examples"
printed image mapped to vectors: [1.jpg, tensor([...]), 2.jpg, ...]

foto search "white blossom tree with a bright blue background"
[('1.jpg', 0.3025693893432617), ('2.jpg', 0.0745328739285469), ('6.jpg', 0.05459561198949814), ('7.jpg', 0.04966405779123306), ('4.jpg', 0.04040240868926048), ('9.jpg', 0.02966780588030815), ('8.jpg', 0.023829633370041847), ('10.jpg', 0.0238296240568161), ('3.jpg', 0.022160224616527557), ('5.jpg', -0.011626838706433773)]

incorrect after had trying to implement indexing only changes feature (should be 9)

### concepts learnt:
- open-clip
- model has 2 modes: evaluation (testing, validation) & training
- tensor reshaping and batching
- pathlib & cli
- lru when loading heavy models
- torch.nograd when the model is being ran

### tasklist:
- implement pytest for unit testing and ci/cd
- when updating index, especially from the SAME folder, ONLY index the newly updated contents (changed images or newly added), not reiterating the same ones