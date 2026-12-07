import webview

class Api:

    def process_img_path(self, img_path: str) -> dict:
        print(img_path)
        # Model call
        pred = "Dummy"
        cert = 99.0
        return {"pred": pred, "cert": f"{cert} %"}


if __name__ == "__main__":
    api = Api()
    webview.create_window("Api", "index.html", js_api=api)
    webview.start()
