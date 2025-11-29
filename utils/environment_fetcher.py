import yaml
import os


def fetch_env_settings(env_yaml=''):
    OS_ENV = {
        'DATA_BASE_PATH': os.environ.get('DLENV_DATA_BASE_PATH', ''),
        'RESULT_BASE_PATH': os.environ.get('DLENV_RESULT_BASE_PATH', ''),
        'PROJECT_PATH': os.environ.get('DLENV_PROJECT_PATH', ''),
        'MLFLOW_BASE_PATH': os.environ.get('DLENV_MLFLOW_BASE_PATH', ''),
    }

    try:
        with open(env_yaml, 'r') as f:
            yaml_cfg = yaml.load(f, Loader=yaml.FullLoader)
        env = yaml_cfg.get('ENVIRONMENT', yaml_cfg.get('environment', yaml_cfg.get('Environment', OS_ENV)))
    except FileNotFoundError:
        env = OS_ENV
    return env