"""Prepare the final phase 4 requests using the local CPU tokenizers."""

import json
import os
from difflib import SequenceMatcher
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "phase4"

QA = (
    ("comic-panel", """
    我在校对一页漫画。编辑约定，画面外的旁白放方框，人物心里想的话放云框，说出口的话用带尖角的圆框。这一格里，小游一路没有开口，只在心里嘀咕「要迟到了」。美编应该给这句台词画哪种框？请只写框名。
    """),
    ("sticker-sheets", """
    我给社团的活动包补圆贴，每包要放一枚。印厂按整张供货，每张可以裁出六枚。周六要装四十三包，桌上已有八枚可以直接用。至少还要向印厂拿几整张？请只写张数，保留单位。
    """),
    ("lesson-submissions", """
    我在给手语学习小组写周报，统计本周有多少个注册学员账号独立交过练习。本周指周一零点到周日午夜，一个账号交几次都只计一人。后台把实际交作业标为「已提交」，只存草稿和助教用演示账号做的示范均不算。

    周一，H2 把第一课练习存为草稿，K4 独立提交了第一课。
    周二，助教用演示账号 D1 示范交作业，后台也记了一条「已提交」。
    周四，H2 录完手势，将自己的草稿正式提交。K4 补录后又交了一遍。
    周六，M6 独立提交了第二课练习。周日，R8 只保存了录像草稿。
    下周一上午，R8 按下提交键。整理表格时有人把这一行连同周末的草稿抄到了旧表尾部，记录上的时间无误。

    看时间和记录内容，这周应填多少人？请在人数后用括号列出达标账号，按字母顺序写。
    """),
    ("night-school-move", """
    北岚夜校在校史墙上留了一处空格，准备写「第一次在青禾巷新校舍给正式班上课的日期」。志愿者收到几份年份相近的材料。这里的正式班指在校生按课表到场、教师授课并点名的班，内部试讲和开放参观另记。请按材料填写，日期要精确到日。

    一、搬迁请示。二〇〇三年十一月十九日，夜校请求次年春天从旧糖厂迁出。附件列出三处候选地点。青禾巷排在第一位，理由是下班后的学员可以步行过去。经办人在十二月二日的回函上圈了同意，末尾留了一句「开班日期由校方查定后另行通知」。回函没有附新课表。

    二、钥匙交接。二〇〇四年二月二十七日，房管员将青禾巷两间教室和一间备课室的钥匙交给校务员。收条背面写着周末要搬桌椅，黑板得等木工装好挂钩才能上墙。那一周的结业练习仍在旧糖厂进行，老学员的借书卡也暂时留在原处。

    三、试讲便条。三月三日晚，教算术的两位老师在青禾巷各试讲一小段，校务员坐在最后一排看黑板上的字是否清楚。参加者在便条下都签了名，共三位，分别是两位教师和校务员。第二天贴出的招生单写着「下周起启用」，排字时省去了星期几。

    四、当月点名册。第一张表的表头印着三月一日，代表印表月份。第一次实际填写的一栏手写「三月八日，周一，青禾巷东教室」，记录成人算术班晚七点到课十七人，末行有任课老师签字。三月九日的写作班也填了新教室。学期末按班归档时，有人把这两页对调过，日期和签名都还能读清。

    五、学员家书。一位学员在三月九日写道：「昨天是我们头一次走到青禾巷去上晚课。先生先点名，再请我在新黑板上列一道除法。」寄信封上的邮戳是三月十一日，家里在信纸边上用铅笔记下的收信日是三月十二日。志愿者已核实信中所说的「我们」就是当期成人算术班。

    六、落成纪念。三月二十日的合影卡纸印着「新舍揭牌」。校长的发言稿感谢老师和学生在过去两周边上课边帮着归置教具。后来街坊口述的「春分前后正式开门」谈的是这场对居民开放的仪式。

    校史墙该填哪一天？另写出能从校方和学员两边相互印证的两份材料名称，限一行。
    """),
)

CODE = (
    ("color-channel", """
    I'm finishing a Python color picker. Convert one normalized channel to an integer from 0 through 255, including both endpoints. Values outside the range must clamp to the nearer endpoint. Examples: channel(-0.1) is 0, channel(0.25) is 64, and channel(1.3) is 255. Supply just the final indented return statement.

    def channel(value: float) -> int:
        scaled = round(255 * value)
    """),
    ("drawing-bounds", """
    I need the last statement of bounds() in a Python vector drawing editor. Rect uses Cartesian coordinates. The edges must enclose every vertex and touch the extremal coordinates even if all vertices fall on the same line. Return only the missing indented line.

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Vertex:
        x: int
        y: int

    @dataclass(frozen=True)
    class Rect:
        left: int
        bottom: int
        right: int
        top: int

        def contains(self, point):
            return (self.left <= point.x <= self.right
                    and self.bottom <= point.y <= self.top)

    def drag_handle(rect):
        return Vertex(rect.right, rect.top)

    # A single anchor produces a zero-size selection. For the anchors
    # (-7, 4), (2, -3), and (-5, 1), the handle ends up at (2, 4).
    # Callers may hand us the generator returned by a path reader.
    def bounds(vertices):
        points = list(vertices)
        if not points:
            return None
        xs = [point.x for point in points]
        ys = [point.y for point in points]
    """),
    ("theme-option", """
    Complete the final function in this Python module for an editor's theme preferences. Continue from the unfinished if block. Return just the missing lines, with their indentation.

    from copy import deepcopy

    DEFAULT_THEME = {
        'panel': {
            'title': {'size': 14, 'italic': False},
            'footer': {'text': None},
        },
        'gutter': {'width': 0, 'guides': []},
    }

    def fresh_theme():
        return deepcopy(DEFAULT_THEME)

    def set_footer(theme, message):
        theme['panel']['footer']['text'] = message

    # The inspector supplies nonempty, dot-separated paths with no empty
    # components. A dictionary key may hold any value, including None.
    # Given fresh_theme(), the following lookups should all succeed:
    #     'panel.title.italic' -> False
    #     'panel.footer.text'  -> None
    #     'gutter.width'       -> 0
    # By contrast, 'panel.title.size.unit' and 'header.font' both give
    # the caller's fallback. A value returned by lookup can be edited by
    # the inspector; the inspector asks fresh_theme for an isolated copy.
    def lookup(theme, path, fallback):
        node = theme
        for key in path.split('.'):
            if not isinstance(node, dict) or key not in node:
    """),
    ("sudoku-pencil", """
    Our Sudoku practice app is missing the last lines of its pencil-mark helper. A legal pencil mark is a digit from 1 through 9 that is absent from the cell's row, column and 3-by-3 box. Give only the remaining indented lines of the last function. The rest of the file shows the representation used by both the puzzle reader and the practice screen.

    from dataclasses import dataclass

    SIZE = 9
    BOX = 3
    EMPTY = 0
    DIGITS = set(range(1, SIZE + 1))

    @dataclass(frozen=True)
    class Cell:
        row: int
        column: int

        def __post_init__(self):
            if not (0 <= self.row < SIZE and 0 <= self.column < SIZE):
                raise ValueError('cell outside puzzle')

    def read_grid(lines):
        grid = []
        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            if len(line) != SIZE:
                raise ValueError('row must contain nine squares')
            row = []
            for char in line:
                if char == '.':
                    row.append(EMPTY)
                elif char in '123456789':
                    row.append(int(char))
                else:
                    raise ValueError('unknown puzzle character')
            grid.append(tuple(row))
        if len(grid) != SIZE:
            raise ValueError('puzzle must contain nine rows')
        return tuple(grid)

    def write_grid(grid):
        return [''.join(str(n) if n else '.' for n in row) for row in grid]

    def row_values(grid, cell):
        return {digit for digit in grid[cell.row] if digit != EMPTY}

    def column_values(grid, cell):
        return {row[cell.column] for row in grid if row[cell.column] != EMPTY}

    def box_values(grid, cell):
        top = (cell.row // BOX) * BOX
        left = (cell.column // BOX) * BOX
        return {
            grid[r][c]
            for r in range(top, top + BOX)
            for c in range(left, left + BOX)
            if grid[r][c] != EMPTY
        }

    def blank_cells(grid):
        for row_number, row in enumerate(grid):
            for col_number, digit in enumerate(row):
                if digit == EMPTY:
                    yield Cell(row_number, col_number)

    def pencil_grid(grid):
        return {cell: pencil_marks(grid, cell) for cell in blank_cells(grid)}

    def display_marks(marks):
        # The screen uses one fixed slot for each possible digit.
        return ''.join(str(n) if n in marks else ' ' for n in range(1, 10))

    # The practice screen repaints after each move. Asking about an occupied
    # square should return an empty set. For an empty board every mark should
    # be offered; on a partially filled board, each of the three peer groups
    # can rule out a different digit. Keep the board and module-wide DIGITS
    # available for the following calls on other squares.
    def pencil_marks(grid, cell):
        if grid[cell.row][cell.column] != EMPTY:
            return set()
        used = row_values(grid, cell) | column_values(grid, cell)
    """),
)


def structured_prompts():
    yield "word-reveal", dedent("""
        I'm typesetting word-reveal cards for a spelling club. The word on this card is POCKET. Each line uncovers one more letter from the left and uses a dot for each hidden letter. Here is the top of the card:
        P.....
        PO....
        POC...
        Please supply the three remaining lines, ending with the fully revealed word. Print only the masks.
    """)

    roster = ("Iva", "Len", "Mo", "Paz", "Uma")
    yield "weekly-roles", "\n".join([
        "Our weekly user research debrief rotates two jobs. The first name leads, the second takes notes. "
        "Both move one place through the roster Iva, Len, Mo, Paz, Uma, returning to Iva after Uma. "
        "I'm extending the rota for the next two weeks. Keep the two-digit week and the spaces around the arrow.",
        *(f"W{i + 1:02d}  {roster[i % 5]} -> {roster[(i + 1) % 5]}" for i in range(26)),
        "Continue the rota with exactly two new lines.",
    ])

    cells = []
    for rank in range(1, 9):
        for file_number, file_letter in enumerate("abcdefgh"):
            shade = "dark" if (file_number + rank) % 2 else "light"
            cells.append(f"square={file_letter}{rank} | shade={shade} | piece=empty")
    yield "board-cells", "\n".join([
        "I'm transcribing the plain-text fixture for our accessible chessboard renderer. Each square on this "
        "empty board has its own line. Files run a through h within a rank, then restart at a on the next "
        "rank. The square a1 is dark, and adjacent squares have opposite shades. "
        "I stopped two entries short of finishing rank seven.",
        *cells[:54],
        "Please finish rank seven by writing its two remaining lines in this format.",
    ])

    yield "address-switches", "\n".join([
        "I'm making a printed address-switch table for an electronics class. The six switches on the "
        "practice panel are listed left to right from the most significant bit to the least. A 1 means "
        "the corresponding switch is up. The check column is the number of raised switches, which lets "
        "a student check the physical setting without reading the switches again. Each line starts with "
        "the two-digit decimal address, including the leading zero where needed.",
        *(f"address {value:02d} / switches {value:06b} / raised {value.bit_count()}" for value in range(54)),
        "The next handout page has room for two lines. Supply the next two addresses and their switch settings and counts.",
    ])


def earlier_prompts():
    paths = (
        ROOT / "data/phase3/inputs.jsonl",
        ROOT / "results/phase3/pilot-split8/inputs.jsonl",
    )
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            yield json.loads(line)["prompt"]
    calibration = ROOT / "data/phase3/calibration.txt"
    yield from calibration.read_text(encoding="utf-8").strip().split("\n\n")


def normalize(prompt):
    return " ".join(prompt.casefold().split())


def build_rows(target, draft):
    previous = list(earlier_prompts())
    previous_text = {normalize(prompt) for prompt in previous}
    previous_ids = [target.encode(prompt, add_special_tokens=False) for prompt in dict.fromkeys(previous)]
    rows, overlap = [], []
    final_text = set()
    for task, prompts in (("qa", QA), ("code", CODE), ("structured", structured_prompts())):
        for name, source in prompts:
            prompt = dedent(source).strip()
            identity = f"final-{task}-{name}"
            normalized = normalize(prompt)
            if normalized in final_text or any(old in normalized or normalized in old for old in previous_text):
                raise ValueError(f"Reused prompt or complete prior passage at {identity}")
            final_text.add(normalized)
            messages = [{"role": "user", "content": prompt}]
            rendered = target.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = target.encode(rendered, add_special_tokens=False)
            if draft.encode(rendered, add_special_tokens=False) != ids:
                raise ValueError(f"Draft and target tokenizer disagree at {identity}")
            rows.append(dict(id=identity, task=task, prompt=prompt, rendered=rendered, input_ids=ids, input_tokens=len(ids)))
            content_ids = target.encode(prompt, add_special_tokens=False)
            longest = max(SequenceMatcher(None, content_ids, old, autojunk=False).find_longest_match().size
                          for old in previous_ids)
            overlap.append(longest)
    return rows, overlap, len(previous), len(previous_text)


def main():
    from transformers import AutoTokenizer

    target, draft = (AutoTokenizer.from_pretrained(os.environ[key], local_files_only=True, trust_remote_code=False)
                     for key in ("SPECDECODE_TARGET", "SPECDECODE_DRAFT"))
    rows, overlap, earlier_count, distinct_count = build_rows(target, draft)
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "final-inputs.jsonl"
    encoded = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows).encode("utf-8")
    # Keep the initially published inputs. A repeat invocation compares them byte for byte.
    if path.exists():
        if path.read_bytes() != encoded:
            raise ValueError(f"Stored final inputs differ from the source: {path}")
    else:
        with path.open("xb") as handle:
            handle.write(encoded)

    notes = [
        "# 第四阶段最终盲测输入", "",
        "12 条自编单轮请求涵盖中文问答、Python 函数补全和结构化续写，每类 4 条。"
        "题材及数据在最终测试前一次确定。这些请求只做离线 CPU 分词检查，未用模型产出挑题或改题。"
        "最终评测按模型的自然 EOS 停止，每条最多生成 32 个 token。", "",
        "输入使用本地 Qwen3-8B-AWQ 的单轮用户模板，设置 `add_generation_prompt=True`、`enable_thinking=False`。"
        "Qwen3-0.6B 与 Qwen3-8B-AWQ 都以 `add_special_tokens=False` 编码同一份渲染文本，12 条请求的完整输入 ID 逐项相同。"
        "下表输入长度包括模板。", "",
        "按设计长度分为短、中、长三档，各四条。实际长度分别为 76–117、249–310、650–1092 个 token。"
        "手语作业周报比中档参考下沿少 1 个 token，拨码地址表比长档参考上沿多 68 个 token，均保留首次生成的输入。", "",
        f"每条新题都与阶段三开发与留出集、先导集和量化校准原文逐一比对（18 + 18 + 40 = {earlier_count} 条记录，合并相同原文后 {distinct_count} 条）。"
        "忽略大小写与空白差异后，未发现整条重复、包含完整旧材料或被完整包含于旧材料的新题。"
        "最后一列给出与任一旧材料最长的连续相同 token 数，只对原始内容计算，排除模板。"
        "全组最大值是 16，出现在 Python 标准库 dataclass 的导入、装饰器和类声明开头。", "",
        "| 请求 ID | 输入 token | 与旧材料最长连续相同 token |", "| --- | ---: | ---: |",
    ]
    for row, longest in zip(rows, overlap):
        notes.append(f'| `{row["id"]}` | {row["input_tokens"]} | {longest} |')
        print(f'{row["id"]:42} {row["input_tokens"]:4} tokens  prior overlap: {longest}')
    notes.extend(["", "在项目根目录用 Bash 执行 `source scripts/env.sh`，再运行 "
                  '`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$SPECDECODE_PYTHON" -m scripts.phase4_inputs` 可复核已保存的 JSONL。'])
    (DATA / "inputs-notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
