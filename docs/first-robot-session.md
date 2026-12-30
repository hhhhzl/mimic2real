# 第一次上机：三个策略跑组合动作

机器人用三个策略分别跑同一组组合参考动作，同时动捕跟踪它的骨盆：

| 策略 | 配置 | 读骨盆位置 |
|---|---|---|
| 发布的 supermimic_mjlab 权重 | `g1_supermimic_motion_real` | 不读 |
| 带根部位置目标的官方 SuperMimic 策略，训练 10 万次 | `g1_official_supermimic_motion_real` | 读，来自动捕 |
| 同一个策略，训练 5 万次 | `g1_official_supermimic_motion_real` | 读 |

这次上机回答两个问题：三个策略在真机上跟组合动作跟得怎样；动捕实际给出什么（噪声、延迟、
遮挡、刚体相对骨盆的偏移）。下一次训练的位置误差范围取自这些测量。

机器人程序跑在机器人自己的电脑（G1 的 Jetson Orin）上，所有操作都在 GPU 服务器上通过机器人
的 WiFi 用 `tools/robot_remote.py` 完成：把代码和文件拷过去、启动和停止程序、把记录拉回来。
下面的命令都在服务器上、在仓库根目录执行。遥控器按键见
[deployment.md](deployment.md#remote-buttons-of-run_robotpy)。从 Mac 走网线的流程（见
[README](../README.md#run-on-the-robot)）仍然可用。

## 安全

- 遥控器就是急停。机器人动的时候必须有人拿着遥控器。程序跑在机器人上，所以不管网络怎样，
  B 键（阻尼）都有效。
- 新策略吊在龙门架上测。
- 程序在机器人上的 tmux 会话里运行，SSH 或 WiFi 断了程序也不退出。
- `robot_remote.py stop` 发 SIGINT，`run_robot.py` 先让机器人进阻尼，保持 2 秒，再退出；
  SIGTERM 和 SIGHUP 也一样。这套流程里没有任何一步会杀进程。stop 超时就按 B。绝不要
  `kill -9`：机器人会在动作中途突然收不到指令。
- 通过网络启停不是急停。

## 仿真的预测

`tools/sim_check.py` 在 RoboJuDo 的 MuJoCo 里、加上接近真机的扰动，跑了其中 11 个组合动作
（3 个种子，每段最长 30 秒，[deployment.md](deployment.md#simulation-check)）。33 段里的摔倒数，
以及结束时骨盆离参考的距离（33 段里最大的一个）：

| 条件 | 摔倒 5 万 / 10 万 / 发布 | 结束时的最大距离（m）5 万 / 10 万 / 发布 |
|---|---|---|
| 无扰动 | 0 / 0 / 0 | 2.65 / 1.07 / 1.47 |
| 接近真机（传感器噪声、15 ms 延迟、增益误差、动捕） | 0 / 0 / 1 | 3.40 / 4.84 / 2.84 |
| 只加苛刻的动捕误差（3 mm、30 ms、3 cm 和 3° 标定误差、一次 1 秒遮挡） | 6 / 16 / 0 | 6.55 / 5.58 / 1.47 |

- 官方策略在每种条件下关节都跟得比发布权重好；多数情况下结束时离参考只有几厘米，发布权重则
  偏 0.1–1.5 m。
- 它会走远：躲闪之后参考退回起点时，它可能变成向前走、停不下来，30 秒走 2–6 m。它的训练只在
  约 0.6 m 以内奖励骨盆位置。
- 长时间遮挡、动捕位姿一直停在旧值时它会摔：目标是按过时的位置算的。

**这一条上机之后改掉了。** 现在丢了动捕就不再追位置（第 4 步）。仿真检查里的动捕数据流也换成了
第一次上机的实测值：120 Hz，每 5 秒停 80 毫秒，苛刻的一档还有 0.7 秒遮挡和 1.8 秒、4 秒的网络停顿。
10 万次按新的程序重跑了同样的 33 段（最远结束距离的中位 / 最大，m）：

| 条件 | 摔倒，原来的处理 | 摔倒，现在 | 站姿动作的结束距离 | 走路动作的结束距离 |
|---|---|---|---|---|
| 只加动捕误差 | 0 | 0 | 0.07 / 3.9 | 0.75 / 1.9 |
| 只加苛刻的动捕误差 | 33 | 0 | 0.11 / 4.6 | 1.9 / 4.9 |
| 动捕误差，再丢 4 秒 | 33 | 0 | 0.07 / 4.3 | 2.3 / 4.3 |
| 接近真机的全部扰动 | – | 0 | 0.06 / 5.4 | 0.06 / 0.4 |
| 苛刻的全部扰动（加推搡、低摩擦、加重） | – | 4 | 1.1 / 5.4 | 0.3 / 0.9 |

走远还在：没有扰动时最远也有 1.7 m，这要靠重新训练。所以官方策略只吊着跑，并且先量好刚体偏移
（第 3 步）。

## 文件

训练完后在 GPU 服务器上：

| 内容 | 位置 | 拷到（机器人上的仓库里） |
|---|---|---|
| 5 万次导出 | `<outputs>/onboard_sensors/001/portable_policy/` | `policies/official_supermimic_50k/` |
| 10 万次导出 | `<outputs>/onboard_sensors/002/portable_policy/` | `policies/official_supermimic_100k/` |
| 组合动作 | `<outputs>/robot_motions/first_session/` | `data/motions/first_session/` |

每份导出有 `policy_manifest.json`、`policy_weights.npz`（约 45 MB）和
`native_policy_oracle.npz`。加载时检查权重的 SHA-256，并检查网络输出和训练端记录的动作
（`native_policy_oracle.npz`）一致，拷坏的文件当场就会报错。`policies/` 和 `data/` 不进 git。

组合动作文件夹里有 15 个 `.npz` 动作和 `index.json`（每个文件的 SHA-256、分段、事件帧和运动学
检查），整个文件夹一起拷。每个动作都从 RoboJuDo 的默认姿态开始（Y 让机器人到这个姿态，X 从第
0 帧开始跟、不做过渡），保持 1 秒，2 秒过渡到起始姿态，最后停在最后一帧。

| 组 | 动作 |
|---|---|
| 保持 | `stand_home` |
| 站姿下做一个程序 | `stand_duck_shallow`、`stand_retreat`、`stand_side_right`、`stand_side_left` |
| 相位速率 | `stand_side_left_rate_1.2`、`stand_side_left_rate_1.6`（`_1.0` 就是 `stand_side_left`） |
| 关节残差编辑 | `stand_side_left_joint_edit_0.05`、`stand_side_left_joint_edit_0.10` |
| 中途换成另一个程序 | `stand_retreat_then_duck_shallow`、`stand_side_left_then_side_right` |
| 走路中插入一个程序，然后接着走 | `walk_duck_shallow`、`walk_side_left` |
| 只在仿真里跑 | `stand_duck_deep`：左膝速度达到限值的 123 % |

## 0. 上机前，在服务器上

1. 用钥匙登录机器人，只需做一次（会问一次机器人密码）：

   ```bash
   ssh-copy-id unitree@<机器人地址>
   ```

   服务器上开两个终端：终端 A 下命令，终端 B 看程序输出。每个终端都先执行：

   ```bash
   ssh <用户>@<服务器地址>
   cd <服务器上的 mimic2real 仓库>
   export MIMIC2REAL_ROBOT=unitree@<机器人地址>
   export MIMIC2REAL_ROBOT_DIR=<我们的文件夹>/mimic2real   # 机器人上的仓库，相对它的家目录
   R() { python3 tools/robot_remote.py "$@"; }
   OUTPUTS=<服务器上的训练输出文件夹>
   ```

   `R` 定义成函数，在 sh、bash 和 zsh 里都能用（写成变量 `R="python3 ..."` 再用 `$R`，zsh 不会把它
   拆成命令和参数）。下面的命令都写成一行：多行命令里行尾的 `\` 后面如果多了空格，那一行就被
   当成命令的结尾，程序只收到前半截参数。

   机器人是多人共用的：我们的东西都放在它上面的一个文件夹里。机器人需要 tmux
   （`sudo apt install tmux`）；没有 tmux 时 `start` 会拒绝启动，因为程序会跟着 SSH 一起退出。

2. 机器人需要的上游代码，只需做一次（补丁是 Unitree SDK 的 CRC 提速）：

   ```bash
   git submodule update --init --checkout third_party/RoboJuDo-Plus third_party/unitree_sdk2_python third_party/supermimic_mjlab
   git submodule update --init --checkout --depth 1 third_party/cyclonedds
   git -C third_party/unitree_sdk2_python switch -c mac 814556d15970dd2ecf1c9984e845ca02ab07e206
   git -C third_party/unitree_sdk2_python apply "$PWD/patches/unitree_sdk2_python-macos.patch"
   ```

3. 拷代码、在机器人上搭环境：

   ```bash
   R push-code
   R shell -- bash tools/install_robot_env.sh
   ```

   `push-code` 把本仓库的文件（git 跟踪的，以及 git 不忽略的新文件）和机器人需要的那部分
   `third_party/`（RoboJuDo-Plus 的代码和 G1 模型、打过补丁的 SDK、CycloneDDS 源码、发布的
   权重）拷到机器人上的那个文件夹，约 110 MB，并把拷的是哪些提交写进那里的 `DEPLOYED`。每次
   改代码后重新跑一次。
   `tools/install_robot_env.sh` 需要机器人能上网，不用 sudo。它先编译 CycloneDDS，再建
   `.venv-deploy`（Python 3.12 加 `tools/robot_requirements.txt`，torch 用 PyTorch 的 CPU
   版），最后打印 `imports ok`；总共约 1.5 GB。uv、它装的 Python 和下载缓存也都在仓库里
   （`.uv/`），删掉这个文件夹就全部清掉。只有依赖变了或文件夹挪了位置才需要重跑。

4. 拷策略和动作：

   ```bash
   R push $OUTPUTS/onboard_sensors/001/portable_policy policies/official_supermimic_50k
   R push $OUTPUTS/onboard_sensors/002/portable_policy policies/official_supermimic_100k
   R push $OUTPUTS/robot_motions/first_session data/motions/first_session
   ```

5. 在机器人的电脑上给官方策略计时：

   ```bash
   R shell -- .venv-deploy/bin/python tools/time_official_actor.py policies/official_supermimic_100k
   ```

   加载时会和训练端的动作比对。控制循环是 50 Hz，所以一次推理必须远低于 20 ms，99 分位也
   一样。在 G1 的 Orin 上两份导出都是 4.0 ms（99 分位 4.1 ms，2000 次里最慢 4.5 ms）。第 3 步
   的第一次运行也会记录每一拍的耗时。

## 1. 动捕（机器人不动）

1. **在 Motive 里建刚体。**
   - 在骨盆的刚性部位贴 3 个以上标记点：不要共线，两两距离各不相同。
   - 机器人站直、面朝 Motive 的 +x，选中这些点，右键 Create Rigid Body，记下 Streaming ID
     （下面写作 `<ID>`）。Motive 在创建的那一刻把世界坐标轴给了刚体，所以机器人要**双脚踩在地上
     站直**再建，不要吊着建：吊着的机器人会绕绳子转。第一次上机的刚体就这样偏了 46°，读动捕
     位姿的两份策略因此走飞、摔倒。建得再仔细也会差几度，所以第 3 步的第 10 小步还要用记录量
     一次，把修正值交给程序。
   - 每个小球也建成一个刚体：每个球上 3 个以上标记点，各个球的点位排布要互不相同，Motive 才
     分得清；分别记下它们的 Streaming ID。
   - Streaming 面板：打开 Broadcast Frame Data 和 Rigid Bodies，Up Axis 选 Z，单位米。记下
     Local Interface 的地址（Motive 发数据的网口）。G1 和所有小球都在同一个数据流里，转发会全部
     送到机器人。

2. **在动捕机上开转发。** `tools/natnet_relay.py` 只用标准库，单独一个文件
   （[deployment.md](deployment.md#motion-capture)）。先确认动捕机能连到机器人：
   `ping <机器人 WiFi 的 IP>`。然后：

   ```bash
   python natnet_relay.py --motive <Motive 的 Local Interface 地址> --to <机器人 WiFi 的 IP>:1511
   ```

   - 转发跑在 Motive 那台电脑上、Local Interface 选的是 loopback 时，地址填 `127.0.0.1`。
   - Motive 的 Transmission Type 是 Multicast 时，再加 `--multicast`。
   - `--to` 用 IP：动捕机不一定解析得了机器人的主机名。
   - 它每 5 秒打印一次转发了多少包、Motive 跳了多少帧。整个上机过程都让它开着，每次运行都靠
     它送数据。

3. **在机器人上看动捕数据**（终端 A）：

   ```bash
   R shell -- .venv-deploy/bin/python tools/watch_mocap.py --body <ID> --relayed --seconds 30
   ```

   每秒先打印 G1 的一行，看这几项：
   - `fps` 稳定，接近 Motive 的帧率；
   - `skipped` 很少。和转发报告的跳帧数比，差值就是 WiFi 上丢的；
   - `pelvis x y z` 和 `yaw`：面朝 +x 时 yaw 约为 0；
   - `age`：从 Motive 到机器人的延迟；
   - 最后的 JSON 里 `problems` 为空。

   下面每个小球各一行（`body <球的 ID>`）：
   - 这一秒里带着它的帧数和其中被跟踪到的帧数：放着不动时两者应该相等；
   - 位置；
   - 速度（按 Motive 的帧时间算，丢失超过 0.1 秒后重新出现时记为 0）和这一秒里的最高速度。

   这 30 秒里把每个球各扔一次，看它在飞行中是否一直被跟踪、最高速度是否合理。某个球没有出现
   在列表里，说明它的刚体没建好或 Rigid Bodies 没有发出来。

   出问题时：显示 `no tracked pose (other rigid bodies: [...])` 是 ID 填错了；fps 为 0 是数据
   没到机器人，依次看转发的计数、ping、Motive 是否在发。它 20 秒后自己退出。它和机器人程序
   用同一个端口，必须等它退出后再 `start`。

4. **用卷尺量偏移：** 骨盆中心相对刚体原点（标记点的中心）的位置，沿机器人自己的方向量：
   X 向前、Y 向左，单位米，下面写作 `<X> <Y>`。Z 由第一次运行得出（第 3 步）。

## 2. 机器人吊在龙门架上

```bash
R shell -- .venv-deploy/bin/python tools/watch_robot_state.py --interface eth0 --seconds 20
```

这一步只读，不发任何指令。看消息频率、间隔、电机温度、有没有关节顶在限位。这台 G1 的
LowState 是 1 kHz，约 5 % 的消息会以同一个 tick 收到两次（算在 `tick_step` 的 "other" 里），
没有影响：程序只用最新的状态。`eth0` 是 Orin 连机器人内网的网口，也是配置的默认值；不一样时
用 `R shell -- ip -br addr` 查，下面再加 `--net-if`。

## 3. 发布权重（第一次运行顺便测刚体的安装高度）

1. **安全。** 机器人吊在龙门架上，一个人一直拿着遥控器（B = 阻尼）。起始位置在地上贴胶带。
   场地：站姿动作周围留 1.5 m；走路动作前方 5 m、两侧各 1 m。

2. **启动**（终端 A）：

   ```bash
   R start --label released-stand_home -- -c g1_supermimic_motion_real --motion data/motions/first_session/stand_home.npz --mocap-body <ID> --mocap-relayed --mocap-mount <X> <Y> 0
   ```

   它会问 `Start? [y/N]`，输入 `y`。程序一启动就接管 Unitree 自己的控制，关节会软下来，所以
   这时机器人必须吊着。启动后打印 `running as pid ...` 和最后几行日志；如果显示
   `NOT running`，用 `R log --lines 60` 看报错。

   报错是 `ReleaseMode failed with code 7008` 时，Unitree 自己的运动服务没有交出控制，程序在发出
   任何指令之前就退出了。先原样再启动一次；还不行，就在机器人吊着、关节软着的时候按 Unitree
   遥控器的 L2+R2 进调试模式，用第 2 步的只读检查确认第一行是 `motion switcher mode: ''`，再启动。
   调试模式一直保持到机器人重启：机器人是共用的，测完要重启一次。

3. **看输出**（终端 B）：

   ```bash
   R log --follow
   ```

   在这里按 Ctrl+C 只是不看了，不影响程序。等日志出现 `ready in PASSIVE_DEFAULT`。

4. **遥控器按 Y：** 机器人慢慢转到默认姿态。日志先出现 `PASSIVE_DEFAULT -> JOINT_DEFAULT`，
   再出现 `JOINT_DEFAULT interpolation complete`。

5. **放到地上：** 把机器人放下来，双脚平踩在胶带位置；绳子不摘，留一点松量。

6. **遥控器按 X：** 开始跟踪动作。`stand_home` 共 14 秒：默认姿态 1 秒、过渡 2 秒、保持站姿
   10 秒、收尾 1 秒，之后停在最后一帧。

7. **结束：** 14 秒后按 B 进阻尼，机器人变软，由龙门架接住；再按 L1+R1+A，程序退出，tmux
   会话也结束。也可以在终端 A 执行 `R stop`（先阻尼再退出）。过程中任何时候看着不对，直接
   按 B。

8. **拉回记录**（终端 A）：

   ```bash
   R status        # 应显示 run_robot.py is not running
   R pull          # 记录拉到服务器的 outputs/robot_logs/ 和 outputs/robot_runs/
   ```

   每次运行都在机器人上写一份逐拍记录 `outputs/robot_logs/<UTC 时间>_<配置>/` 和一份控制台日志
   `outputs/robot_runs/<时间>-<label>.log`，`R pull` 把两者拷到服务器上的同名文件夹。用动捕时，
   记录文件夹里还有 `natnet.raw`：收到的每一个动捕包原样保存，所以所有刚体（包括小球）和散点
   都以 Motive 的完整帧率留下来，时间和逐拍记录用同一个时钟，可以对齐。

9. **算刚体的安装高度 Z**（在机器人上算：它的环境里有需要的包）：

   ```bash
   R shell -- bash -c '.venv-deploy/bin/python tools/mocap_mount_height.py outputs/robot_logs/$(ls -t outputs/robot_logs | head -1)'
   ```

   用 `stand_home` 第 200 到 600 帧（保持站姿）里有新动捕位姿的拍：`ticks_used` 应该在 400 左右，
   是 0 说明那段时间没有新的动捕位姿。Z 取 `mount_z_from_joints_m`：按关节角算出双脚平踩
   地面时骨盆的高度，减去刚体的高度。`mount_z_from_reference_m` 假定机器人站得和参考一样高
   （0.773 m）；第一次上机时机器人实际低 9 mm，两个数是 0.080 和 0.090。之后每次运行都带
   `--mocap-mount <X> <Y> <Z>`。官方策略的目标直接用骨盆高度；Z 不对的话，身体倾斜 20° 还会让
   跟踪点横向偏 3 cm。

10. **量刚体相对骨盆转了多少**（跑读动捕位姿的策略之前必须做）。发布权重不读动捕，先用它跑
    一个骨盆会前后、左右都倾斜的动作（`stand_side_left` 或 `stand_duck_shallow`）。

    - **启动时：** 程序先比较半秒刚体和 IMU 的倾斜。差 2° 以上，说明刚体不是在机器人站直时建的：
      读动捕位姿的策略会拒绝启动，发布权重只给警告。这时重建刚体最省事。
    - **结束时：** 程序用这次的记录算出刚体的转角，打印在日志最后，并存成记录文件夹里的
      `mount.json`。超过 5° 时是一行 `CALIBRATION IS OFF` 的错误，后面跟着下一次启动要加的参数
      `--mocap-mount-rotation W X Y Z`。

    它逐拍比较 IMU 测到的骨盆倾斜和动捕位姿里的倾斜：刚体绕竖轴转了多少，前倾在刚体坐标里
    就有多少变成侧倾。显示 `not measured about the vertical` 说明这次运行骨盆倾斜得不够，换一个
    动作，或者把吊着的机器人用手前后左右各扳十几度（程序在任何模式下都记录，不用按 X）。加上参数
    再跑一次同样的动作复查：`mount.json` 里的 `yaw_deg` 应该在 ±2° 以内。想把几次运行合起来算，用
    `tools/mocap_mount_rotation.py <记录文件夹> <记录文件夹> ...`。仿真里官方策略的站立动作偏到 10° 没有影响，
    行走从 5° 起就更偏，20° 起侧步会走飞。

11. **其余动作。** 同一条命令，只改 `--motion` 和 `--label`，按这个顺序：
    1. `stand_home`
    2. `stand_duck_shallow`、`stand_retreat`、`stand_side_right`、`stand_side_left`
    3. `stand_side_left_rate_1.2`、`stand_side_left_rate_1.6`
    4. `stand_side_left_joint_edit_0.05`、`stand_side_left_joint_edit_0.10`
    5. `stand_retreat_then_duck_shallow`、`stand_side_left_then_side_right`
    6. `walk_duck_shallow`、`walk_side_left`

    发布权重不读位置，结束时离胶带有距离是正常的：仿真里是 0.1–1.5 m。

**其他用法：** `R attach` 进 tmux 看程序实时输出。在 attach 里按 Ctrl+C 会让程序先阻尼再
退出；只想离开就先按 Ctrl+B 再按 D。同一时间只能跑一个程序，会话还在时 `start` 会拒绝。

## 4. 官方策略：先 10 万次，再 5 万次，只吊着跑

```bash
R start --label 100k-<motion> -- -c g1_official_supermimic_motion_real --policy-dir policies/official_supermimic_100k --motion data/motions/first_session/<motion>.npz --mocap-body <ID> --mocap-relayed --mocap-mount <X> <Y> <Z> --mocap-mount-rotation <W> <X> <Y> <Z>
```

- `--mocap-mount-rotation` 用第 3 步第 10 小步量出的值。不加它，程序把刚体的坐标轴当成骨盆的：
  策略看到的位置误差方向和参考的行进方向都会转一个角度。
- 没有 `--mocap-body` 程序不启动；刚体的倾斜和 IMU 差 2° 以上也不启动。
- **丢了动捕：** 最新的位姿超过 0.2 秒，策略就不再追位置，只跟姿态，朝向角用陀螺仪接着算；位姿
  回来后用 0.5 秒接回位置误差。丢失期间机器人会像发布权重那样慢慢漂开，仿真里丢 4 秒没有摔过。
  想在丢失太久时让机器人进阻尼，加 `--mocap-stop-on-loss <秒数>`；这个检查在按 Y 之前（被动
  模式）也生效。骨盆的标记点仍然不要被人、绳子或机器人自己的手臂挡住。
- 顺序：`stand_home`、`stand_side_right`、`stand_side_left`、`stand_duck_shallow`、
  `stand_retreat`（仿真里最常走远的一个）、`stand_side_left_then_side_right`，然后是速率和编辑。
  站姿动作都能回到胶带位置后，再跑走路的。
- 参考已经停下（程序之后的保持段），机器人还在往外迈步、离胶带超过 0.5 m 时按 B：这就是仿真
  里看到的走远。日志出现 `Odometry has no fresh pose` 时，下一次运行前先看程序结束时列出的问题：
  `Frames waited up to ... s in the network` 是网络停顿，标记点没有问题；没有这一句才去检查标记点。
- 仿真的预期：站姿动作结束时离胶带只有几厘米。
- 再用 `--policy-dir policies/official_supermimic_50k` 跑一遍，label 里写 `50k`。

## 5. 上机之后

把记录和控制台日志拉回服务器：

```bash
R pull
```

每份记录逐拍包含：关节、指令、耗时、动捕位姿（`mocap_pos`、`mocap_quat_wxyz`）、它的延迟和
Motive 的帧号、这一拍是否有新的跟踪位姿（`odom_source` 为 6）、策略跟的参考帧（`ref_frame`）；
manifest 里有动作文件的 SHA-256、分段和事件帧、Motive 的延迟和跳帧数、见到的其他刚体及其帧数。
同一文件夹里的 `natnet.raw` 有每个小球的完整轨迹，用
`mimic2real.mocap.natnet.raw_log_bodies(<记录文件夹>/natnet.raw)` 按刚体拆成数组（接收时间、
Motive 帧号、位置、姿态、是否跟踪到）。由这些得出动捕的噪声、延迟、遮挡和标定偏移，每个策略在
真机上离参考的漂移，小球和机器人的相对位置，以及在仿真里回放做对比。

**把真机、参考和仿真放在一个画面里看。** 在装了部署环境、又有这些记录的机器上（比如 Mac），先在
仿真里把同一个动作跑一遍并存下轨迹，再回放：

```bash
.venv-deploy/bin/python tools/sim_check.py run -c g1_supermimic_motion --motion data/motions/first_session/<motion>.npz --trace outputs/replays/<motion>_simulation.npz > /dev/null
.venv-deploy/bin/python tools/compare_replay.py --record outputs/robot_logs/<记录文件夹> --motion data/motions/first_session/<motion>.npz --sim simulation=outputs/replays/<motion>_simulation.npz --video outputs/replays/<名字>.mp4
```

橙色是真机（关节来自编码器，骨盆的位置和朝向来自动捕，倾斜来自 IMU），绿色半透明是参考，蓝色
是仿真；三者在策略接管的那一拍对齐，每一帧都处在同一个参考帧。`--video` 写 `.mp4` 或 `.gif`
（没有显示器的机器加 `MUJOCO_GL=egl`），`--view` 开窗口（Mac 上用 `mjpython`）：空格暂停，左右键
单步，R 重来，逗号和句号调速度。官方策略用 `-c g1_official_supermimic_motion --policy-dir ...`，
`--condition mocap+turn-46` 是带着第一次上机那个刚体偏差的仿真。`--sim` 可以给多个。
