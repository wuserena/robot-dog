import gymnasium as gym


gym.register(
    id="Isaac-Minipupper-GridAction-Direct-v0",
    entry_point=f"{__name__}.grid_action_env:GridActionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.grid_action_env_cfg:GridActionEnvCfg",
    },
)

gym.register(
    id="Isaac-Minipupper-GridAction-Stand-v0",
    entry_point=f"{__name__}.grid_action_env:GridActionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.grid_action_env_cfg:GridActionStandCfg",
    },
)
