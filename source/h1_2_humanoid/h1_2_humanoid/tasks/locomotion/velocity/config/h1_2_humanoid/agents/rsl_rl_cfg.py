from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlDistillationAlgorithmCfg,
    RslRlRNNModelCfg
)


@configclass
class HumanoidRoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 200
    experiment_name = "h1_2_rough"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class HumanoidFlatPPORunnerCfg(HumanoidRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 4000
        self.experiment_name = "h1_2_flat"
        self.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
        self.actor.obs_normalization = True
        self.critic.obs_normalization = True
        self.actor.hidden_dims = [512, 256, 128]
        self.critic.hidden_dims = [512, 256, 128]


@configclass
class HumanoidRoughTeacherPPORunnerCfg(HumanoidRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.num_steps_per_env = 24
        self.max_iterations = 30000
        self.save_interval = 200
        self.experiment_name = "h1_2_rough_teacher"
        self.obs_groups = {"actor": ["policy"], "critic": ["policy"]}


@configclass
class HumanoidRoughStudentDistillationRunnerCfg(RslRlDistillationRunnerCfg):
        num_steps_per_env = 24
        max_iterations = 30000
        save_interval = 200
        experiment_name = "h1_2_rough_student"
        obs_groups = {"student": ["policy"], "teacher": ["critic"]}
        student = RslRlRNNModelCfg(
            hidden_dims=[512, 256, 128],
            activation="elu",
            obs_normalization=True,
            rnn_type="lstm",
            rnn_hidden_dim=256,
            rnn_num_layers=1,
            distribution_cfg=RslRlRNNModelCfg.GaussianDistributionCfg(init_std=0.1),
        )
        teacher = RslRlMLPModelCfg(
            hidden_dims=[512, 256, 128],
            activation="elu",
            obs_normalization=True,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
        )
        algorithm = RslRlDistillationAlgorithmCfg(
            num_learning_epochs=4,
            learning_rate=1.0e-3,
            gradient_length=15,
            max_grad_norm=1.0,
            loss_type="mse",
        )