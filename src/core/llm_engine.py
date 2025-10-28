class BaseLLMEngine:
    def generate(self, messages: list, tools: list | None = None, **kwargs) -> str | dict:
        raise NotImplementedError
    
    def generate_from_pdf(self, pdf_bytes: list, messages: list, tools: list | None = None, **kwargs) -> str | dict:
        raise NotImplementedError

    def generate_from_image(self, image_bytes: list, messages: list, tools: list | None = None, **kwargs) -> str | dict:
        raise NotImplementedError
    
    def generate_from_audio(self, audio_bytes: list, messages: list, tools: list | None = None, **kwargs) -> str | dict:
        raise NotImplementedError
    
    def generate_from_video(self, video_bytes: list, messages: list, tools: list | None = None, **kwargs) -> str | dict:
        raise NotImplementedError