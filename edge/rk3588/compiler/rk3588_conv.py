"""Keep the original RKNN compilation command available."""

from .backend.rknn.template import build_model as build_model
from .tools.compile_conv import main


if __name__ == "__main__":
    main()
