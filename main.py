import logging

from utils.logger import setup_logging


logger = logging.getLogger(__name__)


def main():
    logger.info("Hello from ragasevaluationframework!")


if __name__ == "__main__":
    setup_logging()
    main()
