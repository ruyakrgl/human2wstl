# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Centralized logging configuration for WSTL-GP project.

This module provides a single point of control for all logging configuration
across the project, ensuring consistent formatting and behavior.

Usage:
    # In any module that needs logging
    from utils.logging_config import setup_logging, get_logger

    # Setup logging once (typically in main script)
    setup_logging(level='INFO', format_type='detailed')

    # Get a logger for your module
    logger = get_logger(__name__)
    logger.info("Your message here")
"""

import logging
import sys
from typing import Literal

# Define logging format presets
LOGGING_FORMATS = {
    "simple": "%(levelname)s - %(message)s",
    "basic": "%(asctime)s    %(levelname)s - %(message)s",
    "detailed": "%(asctime)s    %(levelname)s    %(funcName)s:%(lineno)d - %(message)s",
    "debug": "%(asctime)s    %(name)s    %(levelname)s    %(filename)s:%(lineno)d    %(funcName)s() - %(message)s",
}

# Default configuration
DEFAULT_FORMAT = "detailed"
DEFAULT_LEVEL = logging.INFO
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_logging_initialized = False


def setup_logging(
    level: str | int | None = None,
    format_type: Literal["simple", "basic", "detailed", "debug"] = DEFAULT_FORMAT,
    custom_format: str | None = None,
    date_format: str = DEFAULT_DATE_FORMAT,
    log_file: str | None = None,
    force_reconfigure: bool = False,
) -> None:
    """
    Configure logging for the entire application.

    This should be called once at application startup, typically in the main
    script or entry point. Subsequent calls are ignored unless force_reconfigure=True.

    Args:
        level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL') or int
        format_type: Preset format type ('simple', 'basic', 'detailed', 'debug')
        custom_format: Custom format string (overrides format_type if provided)
        date_format: Date format for asctime field
        log_file: Optional file path to write logs to (in addition to console)
        force_reconfigure: If True, reconfigure even if already initialized

    Example:
        >>> setup_logging(level='DEBUG', format_type='detailed')
        >>> setup_logging(level='INFO', custom_format='%(message)s')
        >>> setup_logging(level='WARNING', format_type='basic', log_file='app.log')
    """
    global _logging_initialized

    if _logging_initialized and not force_reconfigure:
        return

    # Determine log level
    if level is None:
        log_level = DEFAULT_LEVEL
    elif isinstance(level, str):
        log_level = getattr(logging, level.upper(), DEFAULT_LEVEL)
    else:
        log_level = level

    # Determine format string
    if custom_format:
        format_string = custom_format
    else:
        format_string = LOGGING_FORMATS.get(format_type, LOGGING_FORMATS[DEFAULT_FORMAT])

    # Create formatter
    formatter = logging.Formatter(fmt=format_string, datefmt=date_format)

    # Get root logger and clear existing handlers
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(log_level)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Optional file handler
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    _logging_initialized = True


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for the specified module.

    Args:
        name: Logger name (typically __name__ of the calling module)

    Returns:
        logging.Logger: Configured logger instance

    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Application started")
    """
    return logging.getLogger(name)


def set_log_level(level: str | int) -> None:
    """
    Change the global logging level at runtime.

    Args:
        level: New logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL') or int

    Example:
        >>> set_log_level('DEBUG')
        >>> set_log_level(logging.WARNING)
    """
    if isinstance(level, str):
        log_level = getattr(logging, level.upper(), DEFAULT_LEVEL)
    else:
        log_level = level

    logging.getLogger().setLevel(log_level)
    for handler in logging.getLogger().handlers:
        handler.setLevel(log_level)


def suppress_logger(logger_name: str, level: str = "WARNING") -> None:
    """
    Suppress (reduce verbosity of) a specific logger.

    Useful for silencing noisy third-party libraries or imported modules.

    Args:
        logger_name: Name of the logger to suppress (e.g., 'matplotlib', 'urllib3')
        level: Minimum level to show (default: 'WARNING' - only warnings and errors)

    Example:
        >>> suppress_logger('matplotlib')  # Suppress matplotlib logs
        >>> suppress_logger('fastf1', 'ERROR')  # Only show errors from fastf1
    """
    if isinstance(level, str):
        log_level = getattr(logging, level.upper(), logging.WARNING)
    else:
        log_level = level

    logging.getLogger(logger_name).setLevel(log_level)


def suppress_loggers(*logger_names: str, level: str = "WARNING") -> None:
    """
    Suppress multiple loggers at once.

    Args:
        *logger_names: Names of loggers to suppress
        level: Minimum level to show (default: 'WARNING')

    Example:
        >>> suppress_loggers('matplotlib', 'PIL', 'urllib3')
        >>> suppress_loggers('fastf1', 'gurobipy', level='ERROR')
    """
    for name in logger_names:
        suppress_logger(name, level)


# Note: Auto-initialization removed to prevent duplicate handlers
# Call setup_logging() explicitly in your main scripts or entry points
# The first call to get_logger() will use Python's default logging if setup_logging() hasn't been called
