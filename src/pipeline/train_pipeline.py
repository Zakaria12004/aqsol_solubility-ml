from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformer
from src.components.model_trainer import ModelResult, ModelTrainer
from src.config import DataConfig
from src.logger import get_logger

logger = get_logger(__name__)


class TrainPipeline:
    def __init__(self, config: DataConfig | None=None ):
        self.config = config or DataConfig

    def run(self) -> ModelResult:
        cfg = self.config
        df = DataIngestion(cfg).load_data()
        data = DataTransformer(cfg).transform(df)
        return ModelTrainer(cfg).run(data)

def main() -> None:
    result = TrainPipeline().run()
    logger.info("training finished: %s", result)


if __name__ == "__main__":
    main()