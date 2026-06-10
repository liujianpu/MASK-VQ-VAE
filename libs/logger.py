import logging, time, os, json

class DualLogger:
    def __init__(self, parser):
        parser.output_dir = os.path.join(parser.output_dir,parser.dataset,parser.pic1_root,parser.model_name, time.strftime('%Y%m%d_%H%M%S'))
        self.save_log = parser.log_cfgs['save_log']
       
        self.logger = logging.getLogger(parser.model_name)
        self.logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

        if self.logger.hasHandlers(): self.logger.handlers.clear() # 清理旧 handler（确保不会重复输出）
        # 添加终端 handler
        self.console_handler = logging.StreamHandler()
        self.console_handler.setFormatter(formatter)
        self.logger.addHandler(self.console_handler)

        if self.save_log:
            self.namespace_message = "Args:\n" + json.dumps(vars(parser), indent=2) + "\n"
            # 创建日志目录
            os.makedirs(parser.output_dir, exist_ok=True)
            self.log_file_path = os.path.join(parser.output_dir, parser.phase + "_logs.log")
            open(self.log_file_path, "w").write(self.namespace_message)

            # 添加文件 handler
            self.file_handler = logging.FileHandler(self.log_file_path)
            self.file_handler.setFormatter(formatter)
            self.logger.addHandler(self.file_handler)

    def write(self, stream_msg: str, file_msg: str = None, log_parser_if_first=False):
        """
        打印一条日志到终端（stream_msg）和日志文件（file_msg），两者可以不同。
        """
        if file_msg is None:
            file_msg = stream_msg

        # 控制台输出
        if self.console_handler:
            record = self.logger.makeRecord(
                name=self.logger.name,
                level=logging.INFO,
                fn="",
                lno=0,
                msg=stream_msg,
                args=None,
                exc_info=None
            )
            self.console_handler.emit(record)

        # 日志文件输出
        if self.save_log:
        # if self.file_handler:
            if log_parser_if_first and not self.parser_logged:
                self._log_parser_args()

            record = self.logger.makeRecord(
                name=self.logger.name,
                level=logging.INFO,
                fn="",
                lno=0,
                msg=file_msg,
                args=None,
                exc_info=None
            )
            self.file_handler.emit(record)

    # def _log_parser_args(self):
    #     """只在第一次写日志时保存 parser 参数到文件"""
    #     args_str = "Args:\n" + json.dumps(vars(self.parser), indent=2)
    #     record = self.logger.makeRecord(
    #         name=self.logger.name,
    #         level=logging.INFO,
    #         fn="",
    #         lno=0,
    #         msg=args_str,
    #         args=None,
    #         exc_info=None
    #     )
    #     self.file_handler.emit(record)
    #     self.parser_logged = True

    def info(self, msg):
        """同时写入终端和文件（同一内容）"""
        self.logger.info(msg)



# def setup_logger(parser):
#     os.makedirs(os.path.join(parser.log_savepath, parser.model_name), exist_ok=True)
#     # 构造完整日志文件路径
#     log_file_name = f"{time.strftime('%Y%m%d_%H%M%S')}.log"
#     log_file_path = os.path.join(parser.log_savepath, parser.model_name, log_file_name)
    
#     # 配置 logger
#     logger = logging.getLogger(parser.model_name)
#     logger.setLevel(logging.INFO)
#     formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

#     if not logger.handlers:
#         # 输出到终端
#         console_handler = logging.StreamHandler()
#         console_handler.setFormatter(formatter)
#         logger.addHandler(console_handler)
#         if self.parser.save_log:
#             # 输出到文件
#             file_handler = logging.FileHandler(log_file_path)
#             file_handler.setFormatter(formatter)
#             logger.addHandler(file_handler)
#     return logger