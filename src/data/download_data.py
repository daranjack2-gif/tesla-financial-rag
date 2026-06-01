import os
from sec_edgar_downloader import Downloader


def download_tesla_filings():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
    download_path = os.path.join(project_root, "data", "raw")

    print(f"开始下载特斯拉财报，保存路径: {download_path}")

    dl = Downloader("Your Name", "your-email@example.com", download_path)

    print("正在下载 10-K 年报...")
    dl.get("10-K", "TSLA", after="2021-01-01")

    print("正在下载 10-Q 季报...")
    dl.get("10-Q", "TSLA", after="2021-01-01")

    print("所有财报下载完成！")


if __name__ == "__main__":
    download_tesla_filings()
