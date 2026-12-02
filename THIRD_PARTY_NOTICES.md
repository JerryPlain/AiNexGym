# Third-party notices

AiNexGym is released under the Apache License 2.0 (see [LICENSE](LICENSE)). It includes or adapts
the following third-party material.

| Component | Source | License |
|---|---|---|
| AiNex robot description (`src/ainexgym/assets/ainex_description/`: URDF and STL meshes) | [Hiwonder/ainex](https://github.com/Hiwonder/ainex), package `ainex_description` | BSD (as declared in the package's `package.xml`) |
| Reward terms (`src/ainexgym/rewards.py`) | [Humanoid-Gym](https://github.com/roboterax/humanoid-gym) | BSD 3-Clause; the notice is reproduced in the file header |
| Environment scaffolding (`src/ainexgym/env.py`) | Locomotion examples of [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) | Apache 2.0 |

The URDF was generated from the upstream xacro files; the meshes are unmodified.

Runtime dependencies (installed by `pip`, not distributed here): Genesis (Apache 2.0),
rsl_rl (BSD 3-Clause), PyTorch (BSD-style).
