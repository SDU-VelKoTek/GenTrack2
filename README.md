<h1>GenTrack2: An Improved Hybrid Approach for Multi-Object Tracking</h1>

**This repository provides a source-code reference implementation of an improved version of our GenTrack, with concentrations on handling occlusions and smooth trajectories. Here, a new scheme for updating weak tracks is proposed. Besides, a velocity regression is conducted to deal with noises during tracking.**

_For more details of the work in this repository, please check out our documents (provided in the end). It is recommended to read README.md carefully before you start re-implement and re-develop:_

- **An overview of GenTrack family (the description of development phases/versions) is available at [GenTrack Family](https://github.com/SDU-VelKoTek/GenTrackFamily). You are recommended to have a look into the repository before getting started.**

- Same as the previous GenTrack version, the source-code in this repository includes three variants - GenTrack Simple, Strengthen, and Super - facilitating flexible reimplementation at different levels of complexity. However, this work concentrates on the optimization of GenTrack Super. Although a velocity regression was added to GenTrack Simple and Strengthen, they can be further optimized to adapt applications better. Besides, the source-code in this repository is mainly for debugging and re-development. 

- This updated version provides a better performance in compasiron with its former. To understand more clearly about the philosophy of our GenTrack, please visit our [GenTrack](https://github.com/SDU-VelKoTek/GenTrack.git) for related documentations, source-code as well as the detailed guidelines for re-implementations and re-comparisons with other trackers. In that repository, we provided source-code for GenTrack, datasets for evaluations, and baseline implementations (with source-code) of other trackers. The framework and all directories in the source-code are already configured to be independent in the location of the package. For re-implementations and re-comparisons, you can simply git (or download) the package to anywhere (in your PC, Ubuntu or Windows) and run testers as presented in GenTrack repository.

- GenTrack and GenTrack2 providing scalar versions which are readable, mainly for debugging, but high latencies. You can check-out our [GenTrack3](https://github.com/SDU-VelKoTek/GenTrack3.git), which provides alternative approaches, including variant reaching real-time executions, but source-code will be more complex. GenTrack3 also provides a clustering-based tracklet-detection association, "tentative" version to handle track initiation, and a reference implementation guiding how to switch appearance representation between HoG descriptors and other appearance representation (such as DINO).

- The latest implementation of GenTrack is provided in [SODA](https://github.com/SDU-VelKoTek/SODA), where the states of input and output of GenTrack are standardized same as other online trackers (like SORT, ByteTrack, etc.) with better configurations to adapt real-world applications. This SODA repository also provides some KFC-SODA trackers, and a lightweight tracking evaluation using detections saved in text files. For an auto MOT evaluation in a fully online manner, like the way of camera live-stream tracking, with broader options, you can visit our [AutoMOTEvaluation](https://github.com/SDU-VelKoTek/AutoMOTEvaluation). 
     

### Demo Video
A visualization of human tracking can be found in this link: [GenTrack2 Demo Video](https://youtu.be/8y8KOyh6oLM)

### Re-implement this GenTrack2 version:
- To re-implement this version, you can git (or download) package in our [GenTrack](https://github.com/SDU-VelKoTek/GenTrack.git), then simply replace the file "src/genTrack.py" by the file in this repository, then run "src/trackerComparisons.py" (with _tracker = "Super") as in the guidelines.
- To debug the velocity of the object, you just need to copy "src/velDebug.py" together, and enable 3 related lines in updated genTrack.py.   
- To re-compare with other trackers, you just do in the same way as described in [GenTrack](https://github.com/SDU-VelKoTek/GenTrack.git), by changing values of _tracker in "src/trackerComparisons.py" and run.

### Notes:
- Before debugging and re-implementing trackers, please noted to check definitions of their states and ground truth since GenTrack states are in different formats. You can fast check out in "trackersComparisons.py".  State of a target in GenTrack is defined as [_u, v, w, h_] with (_u,v_) is the center, and width _w_ and height _h_ of its bounding box. And, the detection bounding box should be inputted in the same format. 
- You can develop a better appearance similarity (than a standard HoG feature extraction) to obtain better tracking performances of Strengthen and Super variants.
- With this version, you should pay attention to the parameter "DETECTION_THRESH", and make it suitable to your detector. Please check out genTrackTentative.py in our GenTrack3 to handle detection noises better.
- You can do totally same as in [GenTrack](https://github.com/SDU-VelKoTek/GenTrack.git) to evaluate GenTrack2 on [MOT17](https://motchallenge.net/data/MOT17/) and [MooTrack360](https://zenodo.org/records/15470268). The used detections (det.txt) are public, provided alongside public datasets. You can use better detections and/or your private detections. You can also test with different sequences, in the same configuration way.

### [Figure 1] Overview of the proposed method pipeline :
<p align="center">
  <img src="results/Figure1.jpg" alt="Result1" />
</p>

### [Figure 2] An illustration of visual human tracking, with particle visualization :
<p align="center">
  <img src="results/Figure2.jpg" alt="Result2" />
</p>

### [Figure 3] ATA-IDF1-HOTA comparisons of trackers on human tracking :
<p align="center">
  <img src="results/Figure3.png" alt="Result3" />
</p>

### [Figure 4] Examples of target interactions during multi-object tracking :
<p align="center">
  <img src="results/Figure4.jpg" alt="Result4" />
</p>

<h1>Publications</h1>

_[Please cite our publications if you are using this package for your work]_

[1] Toan Van Nguyen, Rasmus Gjerlund K. Christiansen, Dirk Kraft, and Leon Bodenhagen, "_GenTrack2: An Improved Hybrid Approach for Multi-Object Tracking_," arXiv:2510.24410, 2025. _Available at_: [[GenTrack2 Preprint](
https://doi.org/10.48550/arXiv.2510.24410)]  

### See Also:

[2] Toan Van Nguyen, Rasmus Gjerlund K. Christiansen, Dirk Kraft, and Leon Bodenhagen, "_GenTrack: A New Generation of Multi-Object Tracking_," arXiv:2510.24399, 2025. _Available at_: [[GenTrack Preprint](
https://doi.org/10.48550/arXiv.2510.24399)]  

[3] Toan Van Nguyen, Rasmus Gjerlund K. Christiansen, Dirk Kraft, and Leon Bodenhagen, "_GenTrack3: Hybrid Stochastic–Deterministic Online Multi-Object Tracking with Cluster-Aware Association_," 2026. _Available at_: [[GenTrack3 Preprint](https://arxiv.org/abs/2608.09581)]

[4] Toan Van Nguyen, Rasmus Gjerlund K. Christiansen, Dirk Kraft, and Leon Bodenhagen, "_SODA: A Simple Online Data Association Method for Multi-Object Tracking-by-Detection_," 2026. _Available at_: [[SODA Source-code](https://github.com/SDU-VelKoTek/SODA)]

[5] Rasmus Gjerlund K. Christiansen, Toan Van Nguyen, Leon Bodenhagen, and Dirk Kraft, "_AutoMOTEvaluation_," 2026. _Available at_: [[AutoMOT Source-code](https://github.com/SDU-VelKoTek/AutoMOTEvaluation)]
