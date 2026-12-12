# land-cover-from-coordinates

A model gets a place on Earth as longitude and latitude and answers with one of 11 land cover
classes. This repository holds what I built for the Neural Earth Fields Benchmark and Hackathon
(University of Bonn, 7 and 8 December 2026). The commits of the two days are in the
[team repository](https://github.com/neuralearthfields/neuralearthfields-team5) of the event.

**Status** - every number on this page comes from the log of a run. At the close of the public
board our team of two was 4th of 6 for accuracy and 6th of 6 for the exact-file score. Handed in
were the wave networks of ideas 3 and 4. The files of ideas 1, 2 and 5 were not, and each section
says why.

## The task

- 5,504,940 labelled points, about 5 km apart. The labels are the classes of the ESA WorldCover map.
- A model is handed in as one ONNX file. It gets coordinates and nothing else, and it runs without
  any of our code.
- Two scores. **Accuracy** at hidden places that lie between the training points. And an
  **exact-file score**, the file size in MB plus the number of wrong training labels squared.

## The ideas, from simple to complex

### 1. A neighbour vote

The 32 nearest training points vote for their class, close ones count more. Nothing is trained.

- The vote is right at 74.0 % of the 2,655 public test points.
- It fits into one hand-in file, with the neighbour search and all training points inside. That
  file has 41.2 MB. It stores the points, so it was not handed in.

### 2. Small networks that copy the vote

A network that stores no training point learns the answers of the vote, at the training points and
at 10 million places in between.

| Network | Numbers stored with | Size | Same answer as the vote |
|---|---|---|---|
| Grids on the 12 faces of the sphere, 48 and 192 cells | 8 bits | 3.42 MB | 95.71 % |
| Three flat grids, 96 and 384 cells | 8 bits | 4.37 MB | 95.18 % |
| The same | 4 bits | 1.35 MB | 94.81 % |
| Three flat grids, 80 and 320 cells | 8 bits | 2.72 MB | 94.46 % |
| The same | 4 bits | 0.99 MB | 94.27 % |

**Same answer as the vote is not accuracy.** It says how well a network copies its teacher, counted
at 1,000,000 fresh places. The vote itself is right at 74.0 % of the public test points, and a
network of this family at 73.7 %. Storing the grid numbers with 4 bits in place of 8 costs about
0.37 points of agreement and makes the file about 3.2 times smaller.

These networks hold grids of numbers. I kept to pure networks for my entries, so they were not
handed in.

My reading of why everything built from the labels alone ends near 74 % - no two labels are closer
than 5 km, and the test asks in between. Satellite data moved that wall, as the next idea shows.

### 3. A satellite teacher and a coordinate student

The file may only see coordinates. So one model that sees satellite data teaches another one that
does not.

1. A **satellite teacher**. A small network reads the AlphaEarth Foundations embedding of a place
   (64 numbers per layer, four coarse layers from 320 m to 2.56 km per pixel) and is joined with
   the neighbour vote.
2. The teacher answers at 15,504,940 places, the training points plus 10 million places in between.
3. A **student** learns these answers from coordinates alone. It is a pure network, 512 trained
   waves on the globe followed by five sine layers. No table and no grid.

Only the student goes into the hand-in file.

The teacher, on blocks of land of 200 km that it never saw

| Model | Right answers |
|---|---|
| Neighbour vote alone | 72.48 % |
| Satellite network alone | 83.56 % |
| Both joined, the teacher | 83.82 % |

The student, on the public board (hidden places between the training points)

| Model | Size | Accuracy |
|---|---|---|
| Wave network taught by the neighbour vote | 4.93 MB | 73.36 % |
| The same network taught by the satellite teacher | 4.92 MB | 74.83 % |

The team's best entry was 75.86 % with 41 MB, an average of eight such networks. The averaging
follows a teammate's recipe and is not part of this repository.

### 4. One network per strip of the globe

The exact-file score counts the wrong training labels. One network cannot hold 5.5 million labels,
it has a quarter of a number per label. So the globe is cut into 16 strips of longitude with equal
numbers of points, and each strip gets its own network. The joined file sends a place to the
network of its strip.

| Model | Size | Wrong labels of 5,504,940 |
|---|---|---|
| One wave network | 4.92 MB | 1,189,300 |
| 16 strip networks | 94.28 MB | 196 |

### 5. Files that give every training label back

| File | Size | Wrong labels of 5,504,940 | Checked with |
|---|---|---|---|
| Lookup table, 4 bits per cell, cells in Hilbert order | 1.04 MB | 0 | the grader's software versions |
| A tiny 4-bit grid network plus a table of its mistakes | 1.50 MB | 0 | the grader's software versions, and rebuilt bit for bit |
| The neighbour vote of idea 1 with all training points inside the file | 41.2 MB | 0 | the grader's software versions |

These files store the labels or the points. The event asked for an implicit neural model, so they
were not handed in. The code for the second file is not in this first version.

## Other embeddings in place of AlphaEarth

After the event I put three other public embeddings into the teacher test of idea 3. A small
network reads the embedding of a place and is scored on blocks of land of 200 km that it never saw.

| Answer comes from | What it reads at a place | Right answers alone | Joined with the neighbour vote |
|---|---|---|---|
| Neighbour vote, no network | the labels nearby | 72.48 % | |
| Network on AlphaEarth Foundations, four layers | an embedding of satellite images, pixels of 320 m to 2.56 km | 83.56 % | 83.82 % |
| Network on AlphaEarth Foundations, only its coarsest layer | the same, pixels of 2.56 km | 76.84 % | 77.23 % |
| Network on the Clay 1.5 embeddings by LGND, from images of June 2024 | an embedding of satellite images, cells of 2.56 km | 72.90 % | 75.24 % |
| Network on MIND, 64 numbers | an embedding worked out from the coordinates | 63.82 % | 70.18 % |
| Network on SatCLIP, 256 numbers | an embedding worked out from the coordinates | 62.55 % | 69.93 % |

All rows are scored on the same 3,852,661 points. A place without an embedding counts too. There
the network alone answers with the most common class, and the joined model with the vote. Of all
5,504,940 training points, 0.22 % have no Clay cell. The rows for the coarsest AlphaEarth layer and
for Clay treat a place as without an embedding when AlphaEarth or Clay is missing there.

MIND and SatCLIP take only the coordinates of a place. They still carry knowledge from images.
SatCLIP was trained against satellite images, and MIND was taught to copy other embeddings,
AlphaEarth among them.

- **Same cell size** - Clay is 3.9 points behind the coarsest layer of AlphaEarth. Twelve training
  recipes for each input changed neither result by more than 0.1 points.
- **Next to AlphaEarth** - MIND or SatCLIP as extra input did not help in this test, see the
  limits below. The network alone was 0.1 to 4.4 points lower than with AlphaEarth only, on the
  same points.
- **Inside the student** - four students learned from the neighbour vote, with 10 % of the training
  points kept out of the vote and of the training. At those points the wave network of idea 3 was
  right at 72.52 %, a network that starts from the trained weights of SatCLIP at 72.30 %, the same
  network from a random start at 72.17 %, and SatCLIP with its weights kept fixed and only the
  layers on top trained at 71.97 %. The vote itself, their teacher, was right at 72.57 %. So no
  student beat the vote. One run each.
- **Joined with the vote** - the test picks one of nine joining rules for each input, on land that
  is neither trained on nor scored. The same land also decides at which step the training stops
  and, for the twelve recipes, which one is kept. Each of the nine rules gives the network at least
  half the weight. For MIND and SatCLIP the picked rule is the even mix, the least network weight
  on offer, and it still ends below the vote alone.

**What this does not show.** It is one task. The table uses one kind of small network on embeddings
used as they are, and the student test is one run for each student. The labels and the AlphaEarth
embeddings are from the whole year 2021, the Clay embeddings from one month, June 2024. AlphaEarth
is read as a blend of the four pixels around a place, Clay as the one cell that holds it. In every
test next to AlphaEarth, also the MODIS test in the table below, the extra numbers entered the
network at a larger scale than the AlphaEarth numbers. So these tests were not on equal footing.
Two trainings of the AlphaEarth network gave 83.56 % and 83.49 % alone. Joined with the vote both
gave 83.82 %. The second training left out the few points without MODIS data. Both started from
the same weights. So a gap of 0.07 points alone is no clear difference. The notebooks of these
tests are not in this repository, only the teacher test and the wave network program they build
on.

## What did not work

| Idea | Result |
|---|---|
| A small network that reads the neighbours, in place of the fixed vote | a tie with the vote |
| Learned add-ons on top of the vote | 0.2 to 0.3 points ahead at the spacing they were trained on, behind the vote at a finer spacing |
| The label table as a tensor train, a chain of small blocks | 10.15 MB against 1.04 MB for the plain table |
| A network with tensor train grids | 91.5 % agreement with the vote at 1.72 MB, plain grids reach 94.8 % at 1.35 MB |
| Spherical harmonics as the input of the wave network | not better than trained waves, 71.92 % against 72.56 % on the public board. Both networks have the same three sine layers of 256 after the input and the vote as teacher. Trained waves give the first layer 512 numbers, harmonics 256, so the files are 1.01 MB and 0.80 MB. Both are early networks, before the 4.93 MB network of idea 3 |
| A larger and longer trained student | it fitted the training places better and was not better in between, 74.60 % against 74.83 % on the public board |
| A better teacher | the teacher gained 4.1 points over the night, the student 0.6 |
| MODIS reflectance as a second source | no gain in this test, see the limits in the section above. With MODIS next to AlphaEarth the teacher was right at 83.76 %, with AlphaEarth only at 83.82 %, on the same points. MODIS in place of AlphaEarth gave 71.25 % alone and 73.56 % joined with the vote. Tested after the event, 12 dates of 2021 with pixels of 5 km |

## What is in here

| Path | Idea | Content |
|---|---|---|
| `notebooks/01_neighbour_vote_in_a_file.ipynb` | 1 | the neighbour search and a blend of seven votes, inside one file |
| `notebooks/02_network_that_copies_the_vote.ipynb` | 2 | the small networks, with 8-bit or 4-bit grids |
| `cluster/aef_fetch.py` | 3 | reads the coarse layers of the satellite embeddings at the places |
| `cluster/aef_teacher.py` | 3 | trains the satellite teacher and tests it on land it never saw |
| `cluster/implicit_baseline.py` and `.ipynb` | 3 and 4 | the wave network, with switches for the input, the teacher file and the strips |
| `cluster/regional_zip.py` | 4 | joins the strip networks into one file and counts the wrong labels |
| `notebooks/03_exact_lookup_file.ipynb` | 5 | builds the lookup table file and checks every label |
| `notebooks/utils.py` | 1, 2 and 5 | loading the data, geometry on the sphere, writing and checking a hand-in file |
| `cluster/job_files/` | 3 and 4 | three Slurm job files as templates |

## How to run

**The notebooks.** They are made for Colab. Each one connects your Google Drive, takes `utils.py`
from a Drive folder named `land-cover-from-coordinates` and saves its results there. On your own
machine, keep `utils.py` next to the notebook. Notebooks 01 and 03 run on a processor, notebook 02
needs a graphics card, a T4 is enough. The training file of 34 MB is fetched from the organisers'
public link.

**The cluster code.** It ran on a Slurm cluster with one graphics card per job. Fill in your
partition and account in the job files, then start the jobs from the folder `cluster`.

```bash
# 1. the wave network taught by the neighbour vote. It also saves the places for the next steps
BASELINE_RUNS="learned" BASELINE_SAVE_PLACES=1 BASELINE_TAG=vote sbatch job_files/run_baseline.sbatch

# 2. the satellite embeddings at these places, then the teacher
AEF_LEVELS=5,6,7,8 AEF_FIRST_BYTES=4500000 sbatch job_files/run_aef_fetch.sbatch
TEACHER_LEVELS=5,6,7,8 TEACHER_NAME=_v5 sbatch job_files/run_aef_teacher.sbatch

# 3. the student taught by the satellite teacher
BASELINE_TEACHER_FILE=outputs/teacher_train_v5.npy BASELINE_RUNS="learned" BASELINE_WIDTH=512 BASELINE_DEPTH=5 BASELINE_SHORTCUT=1 BASELINE_STEPS=45000 BASELINE_TAG=teacher sbatch job_files/run_baseline.sbatch

# 4. one network per strip of longitude, then the joined file with its count of wrong labels
for k in $(seq 0 15); do BASELINE_LABELS_ONLY=1 BASELINE_REGION=$k/16 BASELINE_RUNS="random+learned" BASELINE_WAVE_SCALES=15 BASELINE_WIDTH=512 BASELINE_DEPTH=5 BASELINE_SHORTCUT=1 BASELINE_STEPS=25000 BASELINE_WEIGHT_DECAY=0 BASELINE_HARD_SHARE=0.5 BASELINE_TAG=$(printf "reg%02dof16" $k) sbatch job_files/run_baseline.sbatch; done
python regional_zip.py --cuts outputs/strips_16.json --members "outputs/implicit_random_learned_512x5_reg{k:02d}of16.zip" --out outputs/regional_16.zip --check data/worldcover_train.parquet
```

## Data and licences

- **Training points** - the organisers' public file. The code fetches it, it is not stored here.
  The labels come from the ESA WorldCover map.
- **Satellite embeddings** - AlphaEarth Foundations, read from the public copy at Source
  Cooperative. Not stored here.
- **Other embeddings of the comparison** - [MIND](https://huggingface.co/taylor-geospatial/MIND)
  and [SatCLIP](https://huggingface.co/microsoft/SatCLIP-ViT16-L40), both under the MIT licence,
  and the [Clay 1.5 embeddings by LGND](https://source.coop/clay/lgnd-clay-v1-5-sentinel-2-l2a)
  under CC BY 4.0. Not stored here.
- **MODIS of the test after the event** - one model file of the
  [GeoNDC data](https://huggingface.co/datasets/geondc/geondc-data), MODIS reflectance at 5 km,
  listed there under the MIT licence. It is unpacked with version 1.0.0 of the authors' program
  `pygndc`, also MIT. Neither is stored here, and the notebook of that test is not in this
  repository.
- **Public test points** - no code in this repository fetches or reads them.
- **Checking of hand-in files** - it follows the organisers' public starter, which is under the MIT
  licence, Copyright (c) 2026 neuralearthfields.
- **This repository** - MIT licence, see `LICENSE`.

## How this was built

Built with AI coding assistants. I chose the ideas, ran every experiment and checked the numbers
against the logs.
