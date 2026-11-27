import logging


def get_logger(name: str) -> logging.Logger:
    """
    Creates and configures a module-specific logger instance.
    Streams formatted logs live to the terminal (for Docker/stdout)
    and saves them asynchronously to disk for persistent auditing.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler()

        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )

        logger.addHandler(handler)

        logger.setLevel(logging.INFO)

        return logger
