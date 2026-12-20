# EgoPoser (ECCV 2024, Official Code)
#### EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere
[Jiaxi Jiang](https://www.jiaxi-jiang.com/), [Paul Streli](https://www.paulstreli.com), [Manuel Meier](https://manuelmeier.info/), [Christian Holz](https://www.christianholz.net)<br/>

[Sensing, Interaction & Perception Lab](https://siplab.org), Department of Computer Science, ETH Zürich, Switzerland <br/>

[![project page](https://img.shields.io/badge/project_page-siplab_ethz-blue.svg)](https://siplab.org/projects/EgoPoser)
[![paper download](https://img.shields.io/badge/arxiv-paper-red.svg)](https://arxiv.org/abs/2308.06493)

<p align="center">
<img src="figs/teaser.webp" width="100%">
</p>

___________
Abstract
----------
> Full-body egocentric pose estimation from head and hand poses alone has become an active area of research to power articulate avatar representations on headset-based platforms. However, existing methods over-rely on the indoor motion-capture spaces in which datasets were recorded, while simultaneously assuming continuous joint motion capture and uniform body dimensions. We propose EgoPoser to overcome these limitations with four main contributions. 1) EgoPoser robustly models body pose from intermittent hand position and orientation tracking only when inside a headset's field of view. 2) We rethink input representations for headset-based ego-pose estimation and introduce a novel global motion decomposition method that predicts full-body pose independent of global positions. 3) We enhance pose estimation by capturing longer motion time series through an efficient SlowFast module design that maintains computational efficiency. 4) EgoPoser generalizes across various body shapes for different users. We experimentally evaluate our method and show that it outperforms state-of-the-art methods both qualitatively and quantitatively while maintaining a high inference speed of over 600fps. EgoPoser establishes a robust baseline for future work where full-body pose estimation no longer needs to rely on outside-in capture and can scale to large-scale and unseen environments.

Method Overview
----------
**From egocentric video to full-body motion.** SLAM gives the head pose in every frame. Hand tracking gives the hand poses, but only in the frames in which the hands are visible. From these poses, EgoPoser predicts the full-body motion. The figure shows a sequence from Nymeria with the SLAM trajectory of the Aria glasses, hand tracking with WiLoR and the prediction of EgoPoser.
<p align="center"><img src="figs/pipeline.jpg" width="100%"></p>

**Network architecture.** The figure shows the architecture of EgoPoser.

![architecture](figs/architecture.jpg)

> [!NOTE]
> We originally designed EgoPoser for real-time **online** tracking, so it uses only the past and current frames to predict the pose in the current frame. Many later works evaluate **offline**, with past and future frames. We therefore also provide an offline version of EgoPoser, which gives more accurate results. If you compare with EgoPoser, please use the version that matches your setting: the online version for online methods and the offline version for offline methods.

**Field-of-view modeling.** A headset tracks a hand only while the hand is inside its field of view (orange). During training, EgoPoser masks the hands that are outside of it, so the model also predicts the full body when one hand or both hands are not tracked. In the figure, the right hand is tracked and the left hand is not.
<p align="center"><img src="figs/method_fov.jpg" width="600"></p>

**Global motion decomposition.** EgoPoser makes the input independent of the position in the world, in two ways:

| Spatial normalization | Temporal normalization |
|:---:|:---:|
| <img src="figs/method_spatial_normalization.jpg" width="480"> | <img src="figs/method_temporal_normalization.jpg" width="480"> |
| In each frame, the horizontal hand positions are relative to the head. The heights do not change. | In each window, the horizontal positions of the head and the hands are also given relative to their own positions in the first frame. |

**Shape-aware pose estimation.** EgoPoser can also estimate the body shape of the user. The figure shows why this is necessary. Three users of different heights (gray) do the same motion, and the model predicts only the pose with the mean body shape (blue). The short user is predicted with bent knees, and the feet of the tall user float above the floor.
<p align="center"><img src="figs/method_shape.jpg" width="600"></p>

Update: Head-Only Pose Estimation, Offline Evaluation and Aria Support
----------
The models and results in this section are new and are not part of our ECCV 2024 paper.

EgoPoser also works with the head pose only, so it needs no hand tracking.

EgoPoser also supports Aria glasses, with the head pose from SLAM and the hand poses from WiLoR. See [Datasets](#datasets) for the Nymeria dataset.

**Try it on your own data.** You only need a head trajectory:
```
python infer_headonly.py --head_poses head.npy --output body.npz	# offline model
python infer_headonly.py -opt options/train_egoposer_headonly.yaml --checkpoint model_zoo/egoposer_headonly.pth --head_poses head.npy --output body.npz	# online model
```
`head.npy` contains the head poses as an array of shape (T, 4, 4):
* The frame rate is 30 FPS and the unit is meters.
* The z axis of the world points up, and the floor is at z = 0.
* Each matrix is the pose of the SMPL head joint in the world. In the rest pose, its axes are x = left, y = up, z = forward. If you track a headset or glasses, apply the fixed transformation from the device to the head joint first.

`body.npz` contains the SMPL+H parameters (`poses`, `trans`), the positions of 22 joints (`joints`) and the indices of the predicted frames (`frames`).

**Accuracy and speed.** We follow the evaluation protocol of the EgoAllo paper: we train on AMASS and test on its held-out sequences and on [Aria Digital Twin](https://www.projectaria.com/datasets/adt/) (ADT), in windows of 128 frames. For all methods, we skip the first 40 frames, which the online model needs as input.

| Method | Venue | Mode | Parameters | Time for 128 frames | AMASS MPJPE [mm] | AMASS PA-MPJPE [mm] | ADT MPJPE [mm] | ADT PA-MPJPE [mm] |
|---|---|---|---|---|---|---|---|---|
| EgoAllo | CVPR 2025 | offline | 50.4 M | 0.75 s | 115.8 | 84.9 | 155.9 | 103.5 |
| EgoPoser | ECCV 2024 | online | **4.1 M** | 0.18 s | 119.4 | 90.7 | 147.8 | 93.7 |
| **EgoPoser** | ECCV 2024 | offline | 19.5 M | **0.016 s** | **99.5** | **78.8** | **137.8** | **92.1** |

The times are measured on an NVIDIA RTX 4090.

**With egocentric video.** EgoPoser can also use features of the egocentric video as an additional input. We follow the evaluation protocol of the UniEgoMotion paper on EE4D-Motion, but place the predicted body at the input head trajectory for both methods.

| Method | Venue | Input | Parameters | Time for all clips | MPJPE [m] | PA-MPJPE [m] | Hand MPJPE [m] |
|---|---|---|---|---|---|---|---|
| UniEgoMotion | ICCV 2025 | head + video | 88.0 M | 44 min | 0.088 | 0.053 | 0.172 |
| **EgoPoser** | ECCV 2024 | head + video | 19.8 M | **3 min** | **0.087** | **0.052** | **0.164** |
| **EgoPoser** | ECCV 2024 | head | **19.3 M** | **3 min** | 0.090 | 0.057 | 0.197 |

Contents
----------

* [Installation](#installation)
* [Datasets](#datasets)
* [Training](#training)
* [Testing](#testing)
* [Pretrained Models](#pretrained-models)
* [Citation](#citation)
* [License](#license)

Installation
----------
1. Clone this project.
```
git clone https://github.com/eth-siplab/EgoPoser
```

2. Environment

You can install the conda environment by:
```
conda env create -f environment.yml
conda activate egoposer
```
or through pip:
```
pip install -r requirements.txt
```
We test our code on Python 3.10.0.

Datasets
----------
We released EgoPoser on [arXiv](https://arxiv.org/abs/2308.06493) in August 2023, before [Ego-Exo4D](https://arxiv.org/abs/2311.18259) (November 2023) and [Nymeria](https://arxiv.org/abs/2406.09905) (June 2024) were available. For this reason, the paper evaluates EgoPoser on AMASS and HPS. The method is general and is not limited to these two datasets. We now also support Nymeria, which is recorded with Aria glasses.

We adapt the data processing code from [AvatarPoser](https://github.com/eth-siplab/AvatarPoser) and use the same data split:
1. Please download the datasets `BMLrub`, `CMU`, and `HDM05` from [AMASS](https://amass.is.tue.mpg.de/index.html).
2. Download the required body model and placed them in `support_data/body_models` directory of this repository. For SMPL+H body model, download it from http://mano.is.tue.mpg.de/. Please download the AMASS version of the model with DMPL blendshapes. You can obtain dynamic shape blendshapes, e.g. DMPLs, from http://smpl.is.tue.mpg.de
3. Run `prepare_data.py` to preprocess the input data for faster training. The data split for training and testing data in our paper is stored under the folder `data_split`.
4. If you want to test the performance on the HPS dataset, please first download the dataset by clicking on ["HPS result"](https://edmond.mpg.de/file.xhtml?fileId=274749) from [HPS Dataset Website](https://virtualhumans.mpi-inf.mpg.de/hps/download_and_license.html), and then run `prepare_data_hps.py` to preprocess the data.
5. If you want to use the [Nymeria](https://www.projectaria.com/datasets/nymeria/) dataset, please download the recordings and the NymeriaPlus body annotation with the [Nymeria dataset tools](https://github.com/facebookresearch/nymeria_dataset), and install [WiLoR](https://github.com/rolpotamias/WiLoR) for the hand tracking. The input is the pose of the Aria glasses and the wrist poses that WiLoR estimates from the egocentric video. Then run:
```
python prepare_data_nymeria/extract_smplh_30fps_from_nymeriaplus.py --nymeria_root /path/to/nymeria	# body poses
python prepare_data_nymeria/extract_wearer_smplh_fk.py	# joint positions
python prepare_data_nymeria/extract_wearer_ego.py --nymeria_root /path/to/nymeria	# poses of the glasses
python prepare_data_nymeria/extract_wearer_hands_wilor.py --nymeria_root /path/to/nymeria --wilor_root /path/to/WiLoR --split all --fp16	# detect all hands in the video
python prepare_data_nymeria/associate_wearer_hands.py fit	# train the classifier that finds the hands of the wearer
python prepare_data_nymeria/associate_wearer_hands.py apply --split all --thr 0.5	# wrist poses of the wearer
```

Training
----------
To train a model with hand tracking signals always available, please run:
```
python main_train.py -opt options/train_egoposer.yaml
```

To train a model with hand tracking, please run:
```
python main_train.py -opt options/train_egoposer_handtracking.yaml
```

To train a model for the HPS dataset (30 FPS), please run
```
python main_train.py -opt options/train_egoposer_30fps.yaml
```

To train the online and the offline model with the head pose only (30 FPS), please run:
```
python prepare_data_headonly.py --amass_root /path/to/amass
python main_train.py -opt options/train_egoposer_headonly.yaml
python main_train.py -opt options/train_egoposer_headonly_offline.yaml
```

To train the online and the offline model for the Nymeria dataset (30 FPS), please run:
```
python main_train.py -opt options/train_egoposer_nymeria_wilor.yaml
python main_train.py -opt options/train_egoposer_nymeria_wilor_offline.yaml
```

Testing
----------
For testing, please run one of the following commands:
```
python main_test.py -opt options/test_egoposer.yaml	# for full hand visibility
```
```
python main_test.py -opt options/test_egoposer_handtracking.yaml	# for partial hand visibility
```
```
python main_test.py -opt options/test_egoposer_hps.yaml	# for HPS dataset
```
```
python main_test.py -opt options/test_egoposer_nymeria_wilor.yaml	# for Nymeria dataset, online
python main_test.py -opt options/test_egoposer_nymeria_wilor_offline.yaml	# for Nymeria dataset, offline
```
```
python test_headonly.py -opt options/train_egoposer_headonly.yaml --checkpoint model_zoo/egoposer_headonly.pth	# for head-only input, online
python test_headonly.py -opt options/train_egoposer_headonly_offline.yaml --checkpoint model_zoo/egoposer_headonly_offline.pth	# for head-only input, offline
```

Pretrained Models
----------
We provide our pre-trained models on [Google Drive](https://drive.google.com/drive/folders/1b0tc4T8z6vasy7AksYlfw--6dWfzH8wT?usp=drive_link) for EgoPoser. Download the models and put them into `model_zoo`.

Citation
----------

If you find our paper or codes useful, please cite our work:

	@inproceedings{jiang2024egoposer,
	  title={EgoPoser: Robust real-time egocentric pose estimation from sparse and intermittent observations everywhere},
	  author={Jiang, Jiaxi and Streli, Paul and Meier, Manuel and Holz, Christian},
	  booktitle={European Conference on Computer Vision},
	  year={2024},
	  organization={Springer}
	}	  

You may also be interested in our related work:

    @inproceedings{jiang2022avatarposer,
      title={AvatarPoser: Articulated Full-Body Pose Tracking from Sparse Motion Sensing},
      author={Jiang, Jiaxi and Streli, Paul and Qiu, Huajian and Fender, Andreas and Laich, Larissa and Snape, Patrick and Holz, Christian},
      booktitle={Proceedings of European Conference on Computer Vision},
      year={2022},
      organization={Springer}
    }

    @inproceedings{jiang2024manikin,
      title={Manikin: biomechanically accurate neural inverse kinematics for human motion estimation},
      author={Jiang, Jiaxi and Streli, Paul and Luo, Xuejing and Gebhardt, Christoph and Holz, Christian},
      booktitle={European conference on computer vision},
      pages={128--146},
      year={2024},
      organization={Springer}
    }

    @inproceedings{jiang2026egoexomocap,
      title={EgoExoMoCap: Distributed ego-exo human motion capture},
      author={Jiang, Jiaxi and Bhatnagar, Bharat Lal and Yang, Nan and Ma, Lingni and Starke, Sebastian and Kips, Robin and Bertsch, Nadine and Holz, Christian and Bogo, Federica},
      booktitle={European Conference on Computer Vision},
      pages={95--116},
      year={2026},
      organization={Springer}
    }
 

## License
This project is released under the MIT license. Our code is based on our previous project [AvatarPoser (ECCV'22)](https://github.com/eth-siplab/AvatarPoser).
