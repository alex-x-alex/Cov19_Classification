import webview
from predict import predict

class Api:

    def process_img_path(self, img_path: str) -> dict:
        print(img_path)
        pred, cert = predict(img_path=img_path)
        return {"pred": pred, "cert": f"{(cert*100)} %"}


if __name__ == "__main__":
    api = Api()
    webview.create_window("Api", "index.html", js_api=api)
    webview.start()
