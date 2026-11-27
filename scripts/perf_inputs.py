"""Build the phase 3 prompt set with the local target tokenizer (CPU only)."""

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "phase3"


@dataclass
class Case:
    split: str
    task: str
    nominal: int
    name: str
    opening: str
    units: list[str]
    ending: str
    separator: str = "\n"


def sentences(text):
    return [line.strip() for line in text.splitlines() if line.strip()]


def blocks(text):
    # A delimiter between whole Python blocks keeps optional context syntactically intact.
    return [dedent(block).strip("\n") for block in dedent(text).split("\n%%\n")]


def qa_cases():
    return [
        Case("dev", "qa", 128, "museum-map",
             "河湾博物馆大厅的告示写道：纸质地图平日由售票处发放。本周售票处装修，地图临时移到寄存柜台；语音导览仍在服务台领取。",
             sentences("""
             工作人员把三处柜台的名字印成了不同颜色，方便访客辨认。
             今天是装修开始后的第二天，各展厅照常开放。
             旧版参观手册仍然保留去年印制的平面图。
             参观者可以自带笔在纸质地图上标注路线。
             """),
             "今天到馆的游客想领一张纸质地图，应去哪一个柜台？只写柜台名称。"),
        Case("dev", "qa", 512, "tool-library",
             "杉木街工具站允许居民借用折叠工作台。借条原定周六下午归还。工作人员发来的短信说，周六院内铺地，工作台统一改在周日上午九点至十一点交给侧院值班员，归还日以短信为准。侧院在周日中午封闭。",
             sentences("""
             工具站原先只有一间屋子，木工用具和园艺用具挤在同一个柜里，管理员最近才给带轮的工具腾出了独立位置。
             周三借走工作台的居民已经在借条上签了名，台面和夹具当时均能正常使用。
             正门口的小还物箱平时只收卷尺、铅笔和小把手；工作台要展开检查，两侧的锁扣扣紧后才算验收完成。
             工程队需要把周六铺好的地面晾一晚，值班表也随之改到第二天早上。
             借条背面的电话仍然可用，电话留言只登记咨询，不能代替实物交接。
             社区群提到有人周五晚去过正门，那次交的是量尺，与大型物件的归还安排无关。
             刷子若沾了木屑，工作人员会在验收后当面清理，再请归还人签收据。
             当班人员把收据夹在侧院的蓝板夹里，归还人可拍照留存。
             工具站会把验收完成的工作台推回储藏室，下一位预约者从正门领取。
             院墙上的示意图只画了正门入口，侧院的小门在花坛后面。
             临时通知已经由负责签收的值班员复核，施工队不代管借出的物件。
             周二晚上有新手木工课，安排与此次还物各自登记。
             管理员说明改期也适用于前一天借走的工作台，因为检查台面的木架同样要等到院内施工完毕才会搬回来。
             有位邻居认得借条上的旧签名，提出替小张收下工作台。小张翻看还物条款，发现完好状况仍须由工具站现场确认。
             短信上附了一张侧院入口照片。小张打算带上配件盒和借条，以便值班员清点桌腿底下那对可拆卸的夹子。
             社区服务台只负责指路，工作人员手头没有开工具间的钥匙，也没有验收用的印章。
             铺地期间居民可以照常借其他工具，取件地点会写在各自的预约回执里。
             """),
             "小张拿着写有周六的借条来问，工作台这次应在什么时间、交给谁？再用一句话解释依据。"),
        Case("dev", "qa", 1024, "tile-photographs",
             "下面是松桥展馆整理的一组瓷砖壁画修复笔记。馆员要依据照片判断哪两块釉面比上月更暗。上月整面墙在闭馆后用同一盏白灯拍摄。本月东侧的「小船」和「岸柳」两块在下午斜阳下拍摄，其余各块仍用原来的白灯。摄影师确认相机的手动曝光、距离和色卡位置都沿用上月设置。",
             sentences("""
             壁画嵌在展厅旧窗下方，由多块独立烧制的瓷砖拼接而成。釉层起伏很小，侧面看却能见到细密的波纹。
             最初的修复记录只记裂缝，没有记录颜色。为跟踪挂墙后的变化，馆员才请摄影师每月在同一张平面图上标出拍摄位置。
             每张底片都把灰色小卡拍进画面。卡片装在可以移动的小支架上，放在瓷砖边沿，不会挡住需要观察的细线。
             上月拍摄时，工作人员先拉严窗帘，再把白灯搬到地面的白色记号处。摄影师从房间另一头依次拍到窗边。
             拍完的原文件按日期分盘保存，发给志愿者的浏览图则缩小过。摄影师这次核对的是原文件，并把两个月的编号逐张对齐。
             本月馆内正好要换窗帘，轨道只修好了一半。午后的太阳照到东墙，临时负责拍摄的同事就借了窗外的亮光。
             修理工离开时收走了挡光板。志愿者在交接本上特别写下当时墙面很亮，瓷砖边缘却出现一条狭长的阴影。
             拍完窗边的两块后，摄影师等到闭馆才继续工作。其余场景里的墙面已无日光，白灯支架仍按粉笔标记摆放。
             文件上显示的拍摄时间和交接本吻合，时间顺序也能从窗框阴影的位置看出来。两份记录都没有提到更换器材。
             整理人员按景物给每块砖起了简称。船沿和柳梢画在不同的砖上，但两处用了相近的灰绿色，所以它们常被并排展示。
             一位志愿者把两个月的照片放在同一台显示器上，调成相同的显示亮度后，本月那两块看起来仍然更暗。
             负责保管色卡的同事核对了卡号。两个月使用的是同一张卡，纸面没有水渍，收纳时也一直放在不透光的套子里。
             修复员解释过，釉面的反光会随光线方向变化。眼睛看到的深浅还会受到光源颜色的影响，即使相机架得一样高也会如此。
             东边窗户对面有一排浅色柜门，本月拍摄时柜门全部合上。柜门没有遮住光，却让窗前的反光显得更明显。
             展厅的湿度表每周抄录一次，最近几周读数接近。修复员愿意把这些读数放进档案，单凭它们却看不出某块砖是否变色。
             公共相册里的图可以裁掉边缘来方便阅读，档案里的照片始终保留全幅。两组原片的墙缝和支架位置都能对应起来。
             编目人员打算在下次拍摄时多记一项现场条件，好让后来接手的人清楚一张图是在白灯还是在窗边自然光下拍成的。
             闭馆后的半小时可以安排补拍，灯具和原来的标记都还在。补拍不会触碰瓷砖，也不需要拆下墙上的木框。
             负责借灯的同事已经在当周值班表上留下联系时间；有需要时可按上月的摆位重新装灯。
             学校社团想把比对结果写进参观手册，馆员请他们在完成复核前只描述照片上看到的差异。
             下月的全墙拍摄会继续执行原定安排。这次补拍可以单独归档，在文件名末尾加上当天日期。
             地面粉笔记号的照片也保存在交接页上，值班员不用凭记忆寻找光源的位置。
             档案员已预留两组位置供馆员填写现场结论和后续安排。
             修复组有一张透明描图，上面画的是去年检查到的细裂纹。把它覆在照片上可以找回砖的位置，却不能替代对当时光照条件的记录。
             交接人还提醒，补拍时可以让同一个人搬灯，另一个人从相机旁核对灯的位置和窗帘的遮挡情况，避免靠瓷砖反光来猜方向。
             文件夹里的上一份月报专门留有一页比较图，等新照片入档后可以沿用原来的裁切位置，方便读者观察同一处釉纹。
             馆员抽查过其他几块砖，原片中的灰卡和背景深浅接近上月，因此这次可以先从拍摄条件有变化的那两块做起。
             这份记录将交给下月轮班的同事，原来的照片也会保留。
             """),
             "馆员现在应优先补拍哪两块，补拍时要统一哪一项条件？用两句话说明为什么现有照片还不能判定釉面变暗。"),
        Case("holdout", "qa", 128, "sound-calendar",
             "小桐参加「声音日历」猜谜。卡片上规定，鸡鸣代表清晨，蝉鸣代表午后，蛙鸣代表夜晚。本轮扬声器播放的是蝉鸣。",
             sentences("""
             每位选手面前摆着三张纸牌，每张写着卡片上的一个时段。
             主持人会等所有选手举好牌再公布答案。
             这一轮的录音只播放一次，大家已经听清楚了。
             背景布上的月亮是上一轮留下的装饰。
             小桐记下了自己听见的声音。
             """),
             "按照卡片的规则，小桐该选哪个时段？只写答案中的两个字。"),
        Case("holdout", "qa", 512, "orchard-crates",
             "丰谷果园同日装了两批梨。甲批采下时带着露水，装箱前没有晾干；乙批先放在通风架上，表面干了才装箱。两批都用同款有孔纸箱，装同样层数，进了同一间冷库。次日抽查时，甲批底部的衬纸湿了，乙批衬纸仍干。",
             sentences("""
             采摘单写明两批都来自同一排树，挑果的人按同样的个头要求分拣，没有把落在地上的梨装进去。
             抽查员先看了库门附近的一排纸箱，又从两批货的中间各拿了一箱，发现的差别和最初的记录相同。
             纸箱印的供货批次一致，箱底衬纸也是从仓库的同一包里取的。管理员摸过没用完的衬纸，手上没有潮感。
             两位工人分别记下封箱时间，装箱前的处理恰好是他们交班时特别提到的一件事。
             初步记录没有果肉受损的现象，只能说明箱底的纸吸过水，不能据此估计将来会有多少梨腐坏。
             冷库的层架都留了通气空隙，装箱的人也没有把透气孔用胶带封住。
             主管打算下一次从同一筐刚采下的梨里随机分两半，固定存放层位，重新做一遍观察。
             果园每天都要清点可以马上发货的箱数，所以分拣员希望先找到一个当天就能改动的环节。
             箱子的外形和标签都保持原样，后续记录只需添上表面是否有水珠这一栏。
             当天的值班簿上没有记载冷库漏水，也没有发现相邻空箱底部变湿。
             装车的师傅把第一箱梨抬起来时看到衬纸的一角颜色较深，于是请抽查员从箱底拿出整张纸对照，记录水印覆盖的范围。
             摊晾架原本就放在包装台旁，乙批用完也没有挪走。主管如果调整做法，当天采下的下一筐梨就可以用这套架子。
             分拣员补记了两批入库前的箱重。单箱重量会随果子个头变化，现有称重记录无法把水分来自哪里区分开。
             下周还有一批果子准备包装，值班员把新的观察栏画在同一张出库表上。
             冷库门口有挂钟，后续可以把两批的入库时刻记得更细。
             """),
             "如果主管只能先改包装流程的一步，最有根据的是哪一步？请把建议和观察到的差异联系起来。"),
        Case("holdout", "qa", 1024, "ferry-bookings",
             "青苇渡口给周六来往的人整理了几份便笺。北湾班船上午九点开，小客舱还有位置，自行车甲板却已订满。旅客若坚持带整车，十一点从石埠出发的平底船还有车位，需要本人在十点半前到石埠窗口领车牌。九点客舱的电子凭证只能让人进舱；它没有自行车位，也不能转成石埠的车牌。",
             sentences("""
             码头沿河排成两处。北湾紧靠车站，石埠在旧粮仓后。沿堤岸步行大约二十分钟，推着车走也能到，两处检票员分别点名。
             去年客人少时，工作人员偶尔让最后到的骑行者把车靠在舱边。今年改装后过道全部画了黄线，船离岸前必须保持畅通。
             北湾的电子页面把剩余客位显示成绿色，会在已售完的车位旁留一小块灰色。这两行分别计数，颜色不会相互替代。
             一位乘客在群里回忆，自己上个月只出示了一张手机票就登船了。后来他补充，那天是步行到码头，车一直放在家里。
             石埠平底船平时给赶集的人运手推车，也允许旅客带一辆普通自行车。领牌时工作人员要看见车主和实车，量好长度后再分配停放位置。
             周六窗口八点四十五分开门，十点半停止登记。领好车牌的旅客仍需按检票员指示在登船区排队，不能把车牌留给后到的朋友。
             窗口上方挂着钟，值班员说按这个钟的时间结束发牌。周末有时排队，到了岸边还要把自行车推过一段碎石路。
             客运说明写到，船到对岸后北湾和石埠的步行路线在河街会合。两艘船的到达地点虽然接近，出发岸的登记簿却各管各的。
             有游客问能否拆下前轮把车当作随身行李。值班员的回复是普通自行车依旧按整车管理，检票时仍需出示对应船次的牌子。
             写信的居民周五晚上才决定带车探亲，计划周六早上九点到北湾。他手里已经有一份小客舱凭证，打算带的是平时买菜那辆普通自行车。
             渡口外有一家自行车寄放店，晚上七点关门。店家可以替顾客看车，无法把车送到对岸，这点在店门的价目牌上写得很清楚。
             还有一班下午的游船会绕芦苇荡一圈，起点和终点都是北湾。宣传单上的发船时间容易看错，那班船并不承担过河交通。
             石埠管理员每天把领出的车牌数量抄在夹板上。即使码头办公室收到旅客的来电，也只回答余位和路线，电话不能完成登记。
             负责维护网页的同事把窗口说明贴在预约按钮下面。读屏软件会先读客舱剩余数，再读甲板剩余数，最后才读石埠窗口的开放时间。
             当天赶集的摊主可以用货主专用的通道交接成筐蔬菜。通道要验货单，带普通自行车去探亲的人按散客程序办理。
             旧粮仓的钟楼上周停修，司机报站时提到的钟楼只可作地标。居民走到窗口后应看柜台上方那面正常走动的钟。
             岸边新铺的红砖路比旧石阶平坦。沿堤岸推车的人可从低坡口下去，拐到粮仓后面就能望见窗口的布帘。
             朋友提出骑电动车到北湾替他排队。工作人员解释，家属可以帮问哪条队较短，发牌时仍要核对当事人和那辆车。
             船票收据把支付时间印成大字，乘客有时把它误看成开船时间。两处窗口都把本日班次写在木牌上，领牌与开船分列两行。
             如果遇到临时停航，渡口会在两岸张贴新通知。便笺整理时两班船都照常运行，石埠窗口也确认当日仍有普通自行车位。
             镇上志愿者给第一次来的人画了步行图，把能推车通行的坡道单独圈出。图上没有标出任何能够补发车牌的地点。
             居民已经告诉亲友可以晚些见面，首要条件是人和自行车能搭同一班船越河。
             编这份便笺的人在末尾留了空行，好把需要当面做的事和已经在线办好的事分别记清楚。
             石埠靠窗的木架用来放车牌，工作人员按领牌次序登记。
             """),
             "这位居民坚持带自己的整车过河，应改去哪里、最晚何时办理什么手续、乘哪一班？同时说明手中的凭证为什么不够。"),
    ]


def python_case(split, nominal, name, instruction, source, extras, tail):
    return Case(split, "code", nominal, name,
                instruction + "\n\n" + dedent(source).strip(), blocks(extras),
                dedent(tail).strip(), "\n\n")


def code_cases():
    return [
        python_case("dev", 128, "receipt",
            "Supply the missing indented Python statements at the end of this receipt module. Return just the continuation.",
            """
            from dataclasses import dataclass

            @dataclass
            class Item:
                unit_cents: int
                quantity: int
            """,
            """
            def line_total(item):
                return item.unit_cents * item.quantity
            %%
            # An empty basket totals zero cents.
            %%
            # The receipt keeps all amounts as integer cents.
            %%
            def units_sold(items):
                return sum(item.quantity for item in items)
            %%
            # The input may contain two separate lines for one product.
            """,
            """
            def basket_cents(items):
                total = 0
                for item in items:
            """),
        python_case("dev", 512, "quiz-leaderboard",
            "Continue this Python source file inside podium. Use the ordering already defined in the module. Output only the remaining lines of the function.",
            """
            from collections import defaultdict
            from dataclasses import dataclass

            @dataclass(frozen=True)
            class Attempt:
                player: str
                correct: int
                seconds: int

            def standings(attempts):
                totals = defaultdict(lambda: [0, 0])
                for attempt in attempts:
                    score = totals[attempt.player]
                    score[0] += attempt.correct
                    score[1] += attempt.seconds
                return totals

            def ranking_key(entry):
                name, (points, seconds) = entry
                return -points, seconds, name
            """,
            """
            def read_attempt(line):
                name, points, duration = line.rstrip().split("|")
                return Attempt(name.strip(), int(points), int(duration))
            %%
            def practice_round():
                return [
                    Attempt("Eve", 4, 26),
                    Attempt("Ivo", 5, 40),
                    Attempt("Ada", 4, 22),
                ]
            %%
            def report_row(name, tally):
                points, elapsed = tally
                return f"{name}: {points} correct in {elapsed} s"
            %%
            # A quiz may have several rounds. Only a player's aggregate tally
            # enters the final ranking, so each name appears just once.
            %%
            def champion_message(attempts):
                by_name = standings(attempts)
                if not by_name:
                    return "No entries"
                name, tally = min(by_name.items(), key=ranking_key)
                return report_row(name, tally)
            %%
            def example_with_tie():
                # Same points and time; alphabetical order settles the tie.
                return [Attempt("Sol", 3, 19), Attempt("Abi", 3, 19)]
            %%
            # The caller can supply a generator of attempts from an open file.
            %%
            # Each result is a player name, without its reporting label.
            %%
            # A small tournament may have fewer names than places.
            %%
            def attendance(attempts):
                return sorted({attempt.player for attempt in attempts})
            %%
            def quickest(attempts):
                valid = [attempt.seconds for attempt in attempts if attempt.correct]
                return min(valid, default=None)
            %%
            # Ranking uses cumulative time even when a round earned no points.
            """,
            """
            def podium(attempts, places=3):
                '''Return up to places names, best first. Nonpositive places give [].'''
                by_name = standings(attempts)
            """),
        python_case("dev", 1024, "packing-manifest",
            "Finish the Python implementation after the last displayed line. The active function prints nothing. Its result is a list of PackingRow objects. Return only the missing indented source.",
            """
            from collections import defaultdict
            from dataclasses import dataclass

            @dataclass(frozen=True)
            class Request:
                line: str
                product: str
                units: int

            @dataclass(frozen=True)
            class Allocation:
                shelf: str
                units: int

            @dataclass(frozen=True)
            class PackingRow:
                line: str
                product: str
                allocations: tuple
                missing: int

            def allocate(product, wanted, stock):
                '''Consume stock from sorted shelves. Return (allocations, missing).'''
                remaining = wanted
                output = []
                for shelf in sorted(stock.get(product, {})):
                    if remaining == 0:
                        break
                    available = stock[product][shelf]
                    take = min(available, remaining)
                    if take:
                        stock[product][shelf] -= take
                        remaining -= take
                        output.append(Allocation(shelf, take))
                return tuple(output), remaining

            def copy_stock(snapshot):
                return {product: dict(shelves) for product, shelves in snapshot.items()}
            """,
            """
            def read_request(line):
                order_line, item, count = line.rstrip("\\n").split("\\t")
                quantity = int(count)
                if not item.strip() or quantity < 0:
                    raise ValueError(f"bad order line {order_line}")
                return Request(order_line, item.strip(), quantity)
            %%
            def inventory_snapshot(receipts):
                stock = defaultdict(dict)
                for shelf, product, units in receipts:
                    if units < 0:
                        raise ValueError("negative receipt")
                    old_count = stock[product].get(shelf, 0)
                    stock[product][shelf] = old_count + units
                return dict(stock)
            %%
            def summary(row):
                locations = ", ".join(
                    f"{allocation.shelf} ({allocation.units})"
                    for allocation in row.allocations
                )
                text = f"{row.line}: {row.product}"
                if locations:
                    text += " from " + locations
                if row.missing:
                    text += f"; back order {row.missing}"
                return text
            %%
            def excess_by_product(snapshot):
                totals = {}
                for product, shelves in snapshot.items():
                    total = sum(shelves.values())
                    if total:
                        totals[product] = total
                return totals
            %%
            def example_receipts():
                return [
                    ("A-04", "binder", 2),
                    ("D-17", "binder", 7),
                    ("M-01", "folder", 5),
                    ("A-04", "binder", 1),
                ]
            %%
            def missing_units_by_line(rows):
                '''Collect shortages without dropping partially filled orders.'''
                return {row.line: row.missing for row in rows if row.missing}
            %%
            def label_sheet(rows):
                labels = []
                for row in rows:
                    for part in row.allocations:
                        labels.append((part.shelf, row.product, part.units, row.line))
                return sorted(labels)
            %%
            def customer_copy(rows):
                return "\\n".join(summary(row) for row in rows)
            %%
            # Requests retain their incoming order: an earlier line can exhaust
            # a shelf. An empty request still receives a row with zero missing.
            %%
            # The snapshot belongs to the caller and can be reused to estimate
            # what would happen if the request sequence were reordered.
            %%
            # The helper handles a product that has no shelves yet.
            %%
            # PackingRow stores allocations in the order in which shelves were visited.
            %%
            def preview_by_shelf(rows):
                '''List products and quantities the picker will need at each shelf.'''
                grouped = defaultdict(list)
                for row in rows:
                    for part in row.allocations:
                        grouped[part.shelf].append((row.product, part.units))
                return dict(grouped)
            %%
            def allocation_count(rows):
                return sum(len(row.allocations) for row in rows)
            %%
            def handoff_summary(rows):
                rows = list(rows)
                complete = sum(row.missing == 0 for row in rows)
                waiting = len(rows) - complete
                return f"{complete} complete, {waiting} awaiting delivery"
            %%
            def paperwork_for(row):
                if row.missing:
                    return "shortage slip", row.line, row.missing
                return "packing slip", row.line, 0
            %%
            # The delivery desk knows order lines; the picker reads shelf labels.
            # The completed manifest is the link between the two reports.
            %%
            # Unknown products produce a row with their full quantity missing.
            """,
            """
            def packing_manifest(requests, snapshot):
                '''Allocate once per request, preserving input order and the caller's snapshot.'''
                working = copy_stock(snapshot)
                rows = []
                for req in requests:
            """),
        python_case("holdout", 128, "prefix-run",
            "What Python lines come next? Finish the partial function in place; include the indentation.",
            """
            # Readings arrive in collection order.
            morning = [7, 7, 3, 7]
            """,
            """
            # The morning starts with a pair, even though 7 occurs again later.
            %%
            # An equality comparison also works with text labels.
            """,
            """
            def leading_run(samples):
                '''Length of the initial run of equal readings; [] gives 0.'''
                if not samples:
                    return 0
                first = samples[0]
                count = 0
                for value in samples:
            """),
        python_case("holdout", 512, "caption-seek",
            "A caption editor stops at the first cue that covers the playhead. Complete the final Python block and give only the source lines that follow it.",
            """
            from typing import NamedTuple

            class Cue(NamedTuple):
                start_ms: int
                stop_ms: int
                words: str

            def contains(cue, position):
                return cue.start_ms <= position < cue.stop_ms

            def clean_words(text):
                return " ".join(text.strip().split())
            """,
            """
            def make_cue(start, stop, words):
                if start < 0 or stop < start:
                    raise ValueError("inverted interval")
                return Cue(start, stop, clean_words(words))
            %%
            def from_clock(clock):
                minutes, seconds = clock.split(":")
                whole, millis = seconds.split(".")
                return (60 * int(minutes) + int(whole)) * 1000 + int(millis)
            %%
            def as_clock(value):
                seconds, millis = divmod(value, 1000)
                minutes, seconds = divmod(seconds, 60)
                return f"{minutes:02d}:{seconds:02d}.{millis:03d}"
            %%
            def caption_lines(cue):
                return [f"{as_clock(cue.start_ms)} --> {as_clock(cue.stop_ms)}", cue.words]
            %%
            def demo_track():
                return (
                    make_cue(0, 950, "Hello"),
                    make_cue(1300, 2400, "Over the ridge"),
                )
            %%
            # A recording can contain overlapping cues from two speakers.
            # In that case the user's track order resolves the ambiguity.
            %%
            # Seeking at a stop boundary can reach a touching cue on the right.
            %%
            # Keep the original cue and its timing in the result.
            %%
            def dialogue_in(cues, left, right):
                return " ".join(
                    cue.words for cue in cues
                    if cue.start_ms < right and cue.stop_ms > left
                )
            %%
            def time_span(cues):
                if not cues:
                    return None
                return min(c.start_ms for c in cues), max(c.stop_ms for c in cues)
            %%
            # The playhead and all cue boundaries use integer milliseconds.
            %%
            # Silence between cues is common on this track.
            """,
            """
            def first_caption_at(track, playhead_ms):
                '''Return the first containing Cue in track order, or None for a gap.'''
                for cue in track:
            """),
        python_case("holdout", 1024, "rail-transfers",
            "The itinerary module below is incomplete. Append the remainder of transfer_options using the existing change and sort helpers. The caller expects a list of Transfer values.",
            """
            from dataclasses import dataclass

            @dataclass(frozen=True)
            class Leg:
                service: str
                origin: str
                destination: str
                departs: int
                arrives: int

            @dataclass(frozen=True)
            class Transfer:
                first: Leg
                onward: Leg
                wait: int

            def possible_change(first, onward, minimum, maximum):
                if first.service == onward.service:
                    return None
                if first.destination != onward.origin:
                    return None
                wait = onward.departs - first.arrives
                if minimum <= wait <= maximum:
                    return Transfer(first, onward, wait)
                return None

            def connection_order(change):
                return change.onward.arrives, change.wait, change.onward.service
            """,
            """
            def minutes(clock):
                hour, minute = clock.split(":")
                h, m = int(hour), int(minute)
                if h < 0 or not 0 <= m < 60:
                    raise ValueError(clock)
                return h * 60 + m
            %%
            def from_fields(text):
                service, origin, depart, destination, arrive = text.rstrip().split(",")
                start = minutes(depart)
                end = minutes(arrive)
                if end < start:
                    end += 24 * 60
                return Leg(service, origin, destination, start, end)
            %%
            def print_time(absolute):
                days, midnight_offset = divmod(absolute, 24 * 60)
                hour, minute = divmod(midnight_offset, 60)
                suffix = f" +{days}d" if days else ""
                return f"{hour:02d}:{minute:02d}{suffix}"
            %%
            def service_card(leg):
                return (
                    f"{leg.service} {leg.origin} {print_time(leg.departs)}"
                    f" to {leg.destination} {print_time(leg.arrives)}"
                )
            %%
            def outgoing_by_station(legs):
                board = {}
                for leg in legs:
                    board.setdefault(leg.origin, []).append(leg)
                for services in board.values():
                    services.sort(key=lambda leg: (leg.departs, leg.service))
                return board
            %%
            def miniature_timetable():
                return list(map(from_fields, [
                    "Pine,Alder,07:10,Hill,07:38",
                    "Birch,Hill,07:41,Vale,08:00",
                    "Elm,Hill,07:47,Vale,08:04",
                    "Spruce,Hill,07:49,Port,08:06",
                ]))
            %%
            def delay(leg, minutes_late):
                return Leg(
                    leg.service, leg.origin, leg.destination,
                    leg.departs + minutes_late, leg.arrives + minutes_late,
                )
            %%
            def brief(change):
                return f"{change.first.service} / {change.onward.service} ({change.wait} min)"
            %%
            # Timetable minutes share one service-day origin. The onward
            # iterable may contain trains from other stations and either day.
            %%
            # An interchange at exactly either wait limit is available.
            # The helper already applies both inclusive bounds.
            %%
            # A service with the same name is a through ride, not a transfer.
            %%
            # Finishing earlier takes priority over a shorter wait at the interchange.
            %%
            # Keep every eligible ride to the requested destination.
            %%
            def stops_reached(legs, leave_after):
                earliest = {}
                for leg in legs:
                    if leg.departs < leave_after:
                        continue
                    old = earliest.get(leg.destination)
                    if old is None or leg.arrives < old:
                        earliest[leg.destination] = leg.arrives
                return earliest
            %%
            def wait_message(change):
                if change.wait == 1:
                    return "One minute to change"
                return f"{change.wait} minutes to change"
            %%
            def platform_board(legs, station, now):
                departures = [
                    (leg.departs, leg.service, leg.destination)
                    for leg in legs if leg.origin == station and leg.departs >= now
                ]
                return sorted(departures)
            %%
            def arrival_note(change):
                leg = change.onward
                return f"Arrive at {leg.destination} at {print_time(leg.arrives)}"
            %%
            # The route planner accepts a timetable reader as well as a list.
            # The transfer search can read it once in departure order.
            %%
            # Display code will format the result after the search has finished.
            """,
            """
            def transfer_options(first, later, destination, minimum, maximum):
                '''List eligible changes to destination, ordered by connection_order.'''
                choices = []
                for leg in later:
            """),
    ]


def structured_cases():
    indices = range(1, 151)
    return [
        Case("dev", "structured", 128, "greenhouse-csv",
             "Continue the greenhouse tray log. Each tray holds 12 plugs. Use the same CSV columns.\ntray,plugs,inspection",
             [f"G{i:02d},12,ready" for i in indices],
             "Write the next four rows, without the header."),
        Case("dev", "structured", 512, "theater-seats",
             "The theater is numbering seats in a new row from west to east. Every seat in this row uses the same fabric and zone.\n| Seat | Fabric | Zone |\n| --- | --- | --- |",
             [f"| M{i:02d} | linen | upper |" for i in indices],
             "Extend this Markdown table by five seats. Return the new rows alone."),
        Case("dev", "structured", 1024, "locker-ini",
             "The configuration below provisions lockers on the north platform. One section is required for each locker. Its key tag uses the same number as its section.",
             [f"[locker_{i:03d}]\nkey_tag = N{i:03d}\nplatform = north\nstate = empty"
              for i in indices],
             "Provide the next three complete INI sections in sequence.", "\n\n"),
        Case("holdout", "structured", 128, "bakery-ticket",
             "A bakery printer has more identical tickets to issue for today's oat loaves. The number on each ticket increases by one.",
             [f"Ticket {i:02d} :: oat loaf :: collect at counter" for i in indices],
             "Print the following three tickets, one per line."),
        Case("holdout", "structured", 512, "camera-jsonl",
             "A camera is making a run of dark calibration frames with the shutter closed. Newline-delimited JSON:",
             [json.dumps({"frame": i, "exposure_ms": 40, "shutter": "closed"},
                         separators=(",", ":")) for i in indices],
             "Emit the next four JSON objects on separate lines using the current field order and punctuation."),
        Case("holdout", "structured", 1024, "sailing-yaml",
             "The sailing club logs identical orange practice buoys as a YAML sequence. The ID consists of the course letter followed by the next three-digit number.\nbuoys:",
             [f"  - id: W{i:03d}\n    color: orange\n    side: port" for i in indices],
             "Supply three more YAML items at the same indentation level. Start with the next unused ID."),
    ]


def tokenize_case(case, tokenizer):
    """Pick the nearest length obtainable with a prefix of whole context units."""
    best_distance = float("inf")
    for count in range(len(case.units) + 1):
        prompt = case.separator.join([case.opening, *case.units[:count], case.ending])
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        distance = abs(len(ids) - case.nominal)
        if distance < best_distance:
            best_distance = distance
            result = {
                "id": f"{case.split}-{case.task}-{case.nominal}", "split": case.split,
                "task": case.task, "nominal": case.nominal, "prompt": prompt,
                "rendered": rendered, "input_ids": ids, "input_tokens": len(ids),
            }
        if len(ids) >= case.nominal:
            break
    return result


def write_notes(cases, rows):
    text = [
        "# 阶段三输入集",
        "",
        "本实验有 18 条自编单轮提示。dev 和 holdout 各有九条，在问答、Python 代码补全、结构化续写三类任务中各取约 128、512、1024 个输入 token。每个任务与长度组合只有一个题目。重复运行同一题用于观察耗时波动，推断范围限于这批输入。",
        "",
        "问答给出作答需要的中文材料，末尾保留问题。代码题提供英文请求、已有 Python 源码和待续写的函数体。结构化题在同一条输入中给出规律记录，要求写出紧随其后的若干条。两组分别编写了不同的场景、代码和记录格式。六种记录格式依次为 CSV、Markdown 表格、INI、票据行、JSONL 和 YAML。",
        "",
        "脚本读取本地 target tokenizer 和阶段二相同的 Qwen chat template，设置 `add_generation_prompt=True`、`enable_thinking=False`，再以 `add_special_tokens=False` 编码渲染文本。组装时选择最接近目标档位的完整句子、代码块或记录，保留每题结尾。实际长度包含 chat template 的开销。JSONL 同时保存原始提示、渲染文本和整段 token ID。",
        "",
        "主测按每条 24 个输出 token 比较。留出集的三条短输入另做自然 EOS 小测，最长生成 48 个 token。选参使用 dev，holdout 用于测试已选策略。这里的语言、题材和任务类型一同变化，三类任务的差异只描述本输入集。",
        "",
        "先导实验的短问答 umbrella-pickup 曾用于排查数值分叉。正式留出集沿用该位置的 ID，换用新题 sound-calendar。与 `results/phase3/pilot-split8/inputs.jsonl` 逐行比对，其余 17 条记录的原始 JSONL 字节和 token ID 全部相同。",
        "",
        "| 输入 ID | 题材 | 名义长度 | 实际输入 token |",
        "| --- | --- | ---: | ---: |",
    ]
    for case, row in zip(cases, rows):
        text.append(f'| {row["id"]} | {case.name} | {row["nominal"]} | {row["input_tokens"]} |')
    text += ["", "在项目根目录运行 `source scripts/env.sh`，然后运行 "
             "`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \"$SPECDECODE_PYTHON\" -m scripts.perf_inputs` 即可复现。"]
    (DATA / "inputs-notes.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    from transformers import AutoTokenizer

    target = Path(os.environ.get("SPECDECODE_TARGET", ROOT / "models" / "Qwen3-8B-AWQ"))
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True, trust_remote_code=False)
    cases = sorted(qa_cases() + code_cases() + structured_cases(),
                   key=lambda c: (c.split, ("qa", "code", "structured").index(c.task), c.nominal))
    rows = [tokenize_case(case, tokenizer) for case in cases]
    DATA.mkdir(parents=True, exist_ok=True)
    out = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=DATA, prefix=".inputs-",
                                     suffix=".jsonl", delete=False)
    temporary = Path(out.name)
    try:
        with out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        temporary.replace(DATA / "inputs.jsonl")
    finally:
        temporary.unlink(missing_ok=True)
    for row in rows:
        print(f'{row["id"]:24} {row["input_tokens"]:4} tokens')
    write_notes(cases, rows)


if __name__ == "__main__":
    main()
