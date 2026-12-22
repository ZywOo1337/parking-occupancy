import argparse
from pathlib import Path
from tkinter import Tk, messagebox

from parking.detector import Parameters
from parking.workflow import ROOT, export_batch, sample_groups


def main():
    parser = argparse.ArgumentParser(description="固定机位停车场车位占用检测与空闲统计")
    parser.add_argument("--batch", action="store_true", help="用默认参数检测 10 张教师素材并导出")
    parser.add_argument("--output", type=Path, default=ROOT / "检测结果", help="批量导出的目录")
    args = parser.parse_args()
    if args.batch:
        try:
            export_batch(args.output, sample_groups(), Parameters(),
                         lambda done, total, name: print(f"[{done}/{total}] {name}"))
        except (OSError, ValueError) as exc:
            parser.exit(1, f"导出失败：{exc}\n")
        print(f"结果已导出到 {args.output.resolve()}")
        return

    from parking.gui import ParkingApp

    root = Tk()
    try:
        ParkingApp(root)
    except (OSError, ValueError) as exc:
        messagebox.showerror("启动失败", str(exc), parent=root)
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
