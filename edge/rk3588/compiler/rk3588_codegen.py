"""Keep the original device-program export command available."""

from .backend.codegen import emit_program as emit_program
from .backend.codegen import read_device_ir as read_device_ir
from .backend.codegen import run_rk_opt as run_rk_opt
from .tools.emit_program import main


if __name__ == "__main__":
    main()
