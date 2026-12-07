"""Keep the original RKNN inspection command and reader imports available."""

from .backend.program import REGISTER as REGISTER
from .backend.program import TASK as TASK
from .backend.program import TASK_FIELDS as TASK_FIELDS
from .backend.rknn.format import HEADER_SIZE as HEADER_SIZE
from .backend.rknn.format import SIGNATURE as SIGNATURE
from .backend.rknn.format import VERSION as VERSION
from .backend.rknn.format import RknnModel as RknnModel
from .tools.inspect_rknn import main


if __name__ == "__main__":
    main()
