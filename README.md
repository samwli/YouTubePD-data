# YouTubePD: A Multimodal Benchmark for Parkinson's Disease Analysis (Dataset Construction)

**NeurIPS 2023 Datasets and Benchmarks** · [Paper](https://papers.neurips.cc/paper_files/paper/2023/hash/acffd5024f52c3a9ecc8ccb4b75b4e5c-Abstract-Datasets_and_Benchmarks.html) · [Project page](https://uiuc-yuxiong-lab.github.io/YouTubePD/) · [Official code](https://github.com/uiuc-yuxiong-lab/YouTubePD_code)

> This dataset construction code is also part of the official YouTubePD release, [uiuc-yuxiong-lab/YouTubePD_code](https://github.com/uiuc-yuxiong-lab/YouTubePD_code), which includes the models and data access instructions. Please use that repository for the latest version.

Construct and preprocess video dataset for Parkinson's disease (PD) from YouTube. Please see `instructions.md` in `PDRegionExtraction` for extracting PD-informative facial regions--bounding boxes are interpolated by modifying [MMPose](https://github.com/open-mmlab/mmpose) framework. The region extraction can be run on a single V100 GPU. The resulting bounding box coordinates on the YouTube-PD dataset are pre-extracted and included. In the `data_sheets` folder, two data sheets are provided. The first data sheet downloads a balanced PD positive/negative dataset, and the second data sheet downloads only PD-negative videos to expand the dataset. Select the data sheet you want to download from, and construct and preprocess the dataset using `prepare_data.py`.

The dataset also includes region-level annotations in a dictionary format (`region_video_annotations.pkl`) parsed from the data sheets to be loaded into the model. Each video is a key in the dictionary; the corresponding value is an array of strings. Each string is in the format `annotated_frame_num/total_frame_num, region_index, severity, confidence`. The training code directly uses the file in this format to load in region annotations.

The train and test data splits, along with the video level annotations, are included as csv files.

Examples of the processed videos can be found in the `processed_examples` folder. Example videos of two patients are provided, with and without visualized bboxes for each.

## Acknowledgement

Code is largely based on [MMPose](https://github.com/open-mmlab/mmpose).

## Citation

```bibtex
@inproceedings{zhou2023youtubepd,
  title     = {YouTubePD: A Multimodal Benchmark for Parkinson's Disease Analysis},
  author    = {Zhou, Andy and Li, Samuel and Sriram, Pranav and Li, Xiang and Dong, Jiahua and Sharma, Ansh and Zhong, Yuanyi and Luo, Shirui and Kindratenko, Volodymyr and Heintz, George and Zallek, Christopher and Wang, Yu-Xiong},
  booktitle = {Advances in Neural Information Processing Systems (Datasets and Benchmarks Track)},
  volume    = {36},
  pages     = {55140--55159},
  year      = {2023}
}
```
