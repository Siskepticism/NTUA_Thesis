
import gymnasium as gym

##
# Register Gym environments.
##


## -------- FLAT ---------
gym.register(
    id="Velocity-Flat-H1_2-Humanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
       "env_cfg_entry_point": f"{__name__}.flat_env_cfg:HumanoidFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_cfg:HumanoidFlatPPORunnerCfg",
    },
)

gym.register(
    id="Velocity-Flat-H1_2-Humanoid-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:HumanoidFlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_cfg:HumanoidFlatPPORunnerCfg",
    },
)


## -------- ROUGH ---------

gym.register(
    id="Velocity-Rough-H1_2-Humanoid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:HumanoidRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_cfg:HumanoidRoughPPORunnerCfg",
    },
)

gym.register(
    id="Velocity-Rough-H1_2-Humanoid-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
       "env_cfg_entry_point": f"{__name__}.rough_env_cfg:HumanoidRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_cfg:HumanoidRoughPPORunnerCfg",
    },
)

## -------- TEACHER ROUGH ---------

gym.register(
    id="Velocity-Rough-H1_2-Humanoid-Teacher-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_teacher_env_cfg:HumanoidRoughTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_cfg:HumanoidRoughTeacherPPORunnerCfg",
    },
)

gym.register(
    id="Velocity-Rough-H1_2-Humanoid-Teacher-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
       "env_cfg_entry_point": f"{__name__}.rough_teacher_env_cfg:HumanoidRoughTeacherEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_cfg:HumanoidRoughTeacherPPORunnerCfg",
    },
)


## -------- STUDENT ROUGH ---------

gym.register(
    id="Velocity-Rough-H1_2-Humanoid-Student-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_student_env_cfg:HumanoidRoughStudentEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_cfg:HumanoidRoughStudentDistillationRunnerCfg",
    },
)

gym.register(
    id="Velocity-Rough-H1_2-Humanoid-Student-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
       "env_cfg_entry_point": f"{__name__}.rough_student_env_cfg:HumanoidRoughStudentEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_cfg:HumanoidRoughStudentDistillationRunnerCfg",
    },
)