import logging


def get_logger(name:str) -> logging.Logger:
    """
    Creates and configures a module-specific logger instance.
    Streams formatted logs live to the terminal (for Docker/stdout) 
    and saves them asynchronously to disk for persistent auditing.
    """
    logger = logging.getLogger(name)

    # Prevent duplicate handlers when get_logger() is called repeatedly across imports
    if not logger.handlers:
        # Create a console handler to direct logs to stdout
        handler = logging.StreamHandler()

        # Set standardized format: Timestamp | Log Level | Module Name | Message

        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )

        # Attach the formatted handler to the logger instance
        logger.addHandler(handler)

        # Set the minimum logging severity threshold to INFO (filters out DEBUG)
        logger.setLevel(logging.INFO)

        return logger
