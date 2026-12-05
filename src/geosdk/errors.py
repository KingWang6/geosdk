class GeoError(Exception):
    """可以交付给程序生成器和实验记录的结构化错误。"""

    def __init__(self, code: str, message: str, **details):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    def as_dict(self):
        return {"code": self.code, "message": self.message, "details": self.details}
