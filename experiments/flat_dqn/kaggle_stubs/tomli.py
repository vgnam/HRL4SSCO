"""tomli under its standard-library name, for images that do not ship the tomli package."""
from tomllib import TOMLDecodeError, load, loads  # noqa
