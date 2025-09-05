import whisper
import logging
import time
import os
from datetime import datetime
import sys
import yt_dlp
import argparse
import re
import configparser

from typing import Optional, Tuple, Dict, Any
# --- Environment and LLM Libraries ---
from dotenv import load_dotenv
from openai import OpenAI
import google.generativeai as genai

# --- Configuration ---
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# --- Helper Function for Sanitizing Filenames ---
def sanitize_filename(name: str, max_len: int) -> str:
    """Sanitizes a string to be a valid filename and truncates it."""
    # Remove invalid characters
    sanitized = re.sub(r'[\\/:*?"<>|]', '_', name)
    # Truncate to max length
    return sanitized[:max_len]

class LLMSummarizer:
    """
    A class to interact with various Large Language Model providers to generate text summaries.
    Initialization will fail if the required API key for the selected provider is not found.
    """
    def __init__(self, provider: str, model_name: str, temperature: float = 0.7, url=None):
        self.provider = provider.lower()
        self.model_name = model_name
        self.temperature = temperature
        self.client = None
        self.url = url
        self._configure_provider()
        

    def _configure_provider(self):
        """Configures the client based on the provider, raising an error if setup fails."""
        try:
            if self.provider == "openai":
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY environment variable is not set.")
                self.client = OpenAI(api_key=api_key, base_url=self.url)
            elif self.provider == "gemini":
                api_key = os.getenv("GEMINI_API_KEY")
                if not api_key:
                    raise ValueError("GEMINI_API_KEY environment variable is not set.")
                genai.configure(api_key=api_key)
                self.client = genai.GenerativeModel(self.model_name)
            elif self.provider == "deepseek":
                api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("DEEPSEEK_API_KEY or OPENAI_API_KEY environment variable is not set.")
                self.client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com/v1")
            elif self.provider == "openrouter":
                api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENROUTER_API_KEY or OPENAI_API_KEY environment variable is not set.")
                self.client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
            else:
                raise ValueError(f"Unsupported LLM provider: {self.provider}")
            
            logging.info(f"LLM Summarizer configured: Provider={self.provider}, Model={self.model_name}")
        except Exception as e:
            logging.error(f"Failed to configure LLM Summarizer: {e}", exc_info=True)
            raise

    def summarize(self, text: str, title: str = "Video") -> Optional[str]:
        """Generates a summary for the given text using the configured LLM."""
        prompt_template = (
            f"请对下面的内容进行摘要整理, 总结要点, 忽略掉广告; 确保内容准确, 风格一直"
            f"\n\nTranscript:\n{text}"
        )
        
        try:
            if self.provider == "gemini":
                response = self.client.generate_content(
                    prompt_template,
                    generation_config=genai.types.GenerationConfig(
                        temperature=self.temperature,
                        max_output_tokens=1500
                    )
                )
                return response.text
            else:  # OpenAI-compatible APIs
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are a professional summarization assistant."},
                        {"role": "user", "content": prompt_template}
                    ],
                    temperature=self.temperature,
                    max_tokens=8192
                )
                return response.choices[0].message.content
        except Exception as e:
            logging.error(f"LLM summarization failed ({self.provider}, {self.model_name}): {e}", exc_info=True)
            return None



def download_audio_library(video_url: str, output_dir: str, max_len: int, force: bool) -> Optional[Tuple[str, str]]:
    """
    Downloads audio using a progress hook to capture the final filename.
    Relies on yt-dlp's 'overwrites' option to handle existing files.
    """
    os.makedirs(output_dir, exist_ok=True)

    # 使用一个字典在 hook 和主函数之间传递状态
    # 这是一个比使用 nonlocal 更清晰的方法
    download_info: Dict[str, Any] = {
        'filepath': None,
        'title': None,
        'status': None
    }

    def my_progress_hook(d: Dict[str, Any]):
        """
        这个 hook 会在 yt-dlp 报告进度时被调用。
        我们只关心 'finished' 状态，以获取最终的文件路径和标题。
        """
        if d['status'] == 'finished':
            final_filepath = d.get('filename') or d.get('info_dict', {}).get('_filename')
            if final_filepath:
                download_info['filepath'] = final_filepath
                download_info['title'] = d['info_dict'].get('title', 'Unknown Video')
                download_info['status'] = 'finished'
                logging.debug(f"Progress hook: Download finished. File is at {final_filepath}")
        
        elif d['status'] == 'error':
            download_info['status'] = 'error'
            logging.debug("Progress hook: yt-dlp reported an error.")

    # 将所有 yt-dlp 选项合并到一个字典中
    ydl_opts = {
        'format': 'bestaudio/best',

        # 使用模板，让 yt-dlp 自己处理标题和扩展名
        'outtmpl': os.path.join(output_dir, '%(title)s.%(ext)s'),
        # 直接使用 yt-dlp 的文件名长度限制功能
        'trim_file_name': max_len,
        # 'overwrites' 选项完美对应 'force' 参数
        # if force is True, overwrites=True. if force is False, overwrites=False.
        'overwrites': force,
        'quiet': True,
        'noplaylist': True,
    }

    try:
        logging.info(f"Processing audio for video: {video_url}")
        
        # 创建 yt-dlp 实例并开始下载
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.add_progress_hook(my_progress_hook)
            ydl.download([video_url])

        # 下载（或跳过）完成后，检查 hook 是否成功捕获了信息
        if download_info['status'] == 'finished' and download_info['filepath']:
            filepath = download_info['filepath']
            title = download_info['title']
            
            logging.info(f"Audio successfully downloaded/updated to: {filepath}")

            return filepath, title
        
        elif download_info['status'] == 'error':
             # 错误已经在 hook 中或将在下面的 except 块中被记录
             logging.error("yt-dlp reported an error during processing.")
             return None
        else:
            # 这种情况不应该发生，但作为保障
            logging.error("Download process finished, but failed to retrieve final file path from hook.")
            return None

    except yt_dlp.utils.DownloadError as e:
        # 特别处理 yt-dlp 的下载错误，例如“文件已存在”
        # 当 overwrites=False 时，yt-dlp 默认会打印一个消息但不会抛出异常。
        # 但在某些版本或情况下，可能会有 DownloadError。
        if "has already been downloaded" in str(e):
             # 这种情况现在由 'overwrites': False 处理，不太可能进入这里
             logging.warning(f"Audio already downloaded, but was caught as an exception: {e}")
             # 此时我们仍然不知道文件名，所以返回 None
             return None
        else:
            logging.error(f"A download error occurred: {e}", exc_info=False) # exc_info=False 因为错误信息已经很明确
            return None
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}", exc_info=True)
        return None


def transcribe_audio(audio_path: str, model_name: str, output_dir: str, force: bool) -> Optional[str]:
    """Transcribes audio if the transcript doesn't exist, or if force is True."""
    # Create deterministic filename
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}.txt")
    os.makedirs(output_dir, exist_ok=True)

    if os.path.exists(output_path) and not force:
        logging.info(f"Transcript file already exists, skipping transcription: {output_path}")
        return output_path

    if force and os.path.exists(output_path):
        logging.warning(f"--force specified. Overwriting existing transcript: {output_path}")
    
    device = "cpu"
    fp16_enabled = False
    try:
        import torch
        if torch.cuda.is_available():
            device = "cuda"
            fp16_enabled = True
    except ImportError:
        logging.warning("PyTorch not installed. Whisper will run on CPU.")

    try:
        logging.info(f"Loading Whisper model: '{model_name}' (Device: {device})...")
        model = whisper.load_model(model_name, device=device)
        
        logging.info(f"Starting transcription for: {audio_path}")
        start_time = time.time()
        # Using verbose=None for progress bar, which is good practice.
        result = model.transcribe(audio_path, language="zh", fp16=fp16_enabled, verbose=False)
        print() # Add a newline after the progress bar for cleaner logging
        
        elapsed_time = time.time() - start_time
        logging.info(f"Transcription finished in {elapsed_time:.2f} seconds.")
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result["text"])
            
        logging.info(f"Transcription saved to: {output_path}")
        return output_path
    except Exception as e:
        logging.error(f"Failed to transcribe audio: {e}", exc_info=True)
        return None

def main():
    """Main execution function."""
    load_dotenv()
    
    config = configparser.ConfigParser()
    config_file = 'config.ini'
    # Provide default structure
    config['General'] = {'output_dir': 'outputs', 'max_filename_len': '64'}
    config['Whisper'] = {'model': 'medium'}
    config['LLM'] = {'provider': 'openai', 'model': 'gpt-3.5-turbo', 'temperature': '0.7'}
    
    if os.path.exists(config_file):
        config.read(config_file)
        logging.info(f"Loaded configuration from: {config_file}")
    else:
        logging.warning(f"Configuration file '{config_file}' not found. Using default settings.")
        
    parser = argparse.ArgumentParser(
        description="Download, transcribe, and summarize video content.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("urls", nargs="*", help="One or more video URLs.")
    parser.add_argument("--force", action="store_true", help="Force overwrite of all existing files.")
    parser.add_argument("--config", default=config_file, help="Path to the configuration file.")
    parser.add_argument("--output-dir", default=config.get('General', 'output_dir'), help="Root directory for all outputs.")

    args = parser.parse_args()

    if not args.urls:
        logging.critical("CRITICAL: No URLs provided. Please specify URLs via command line.")
        sys.exit(1)

    # --- Strict Parameter Validation ---
    urls_to_process = args.urls
    try:
        llm_summarizer = LLMSummarizer(
            provider=config.get('LLM', 'provider'),
            model_name=config.get('LLM', 'model'),
            temperature=config.getfloat('LLM', 'temperature'),
            url=config.get('LLM', 'url', fallback=None)
        )
    except Exception as e:
        logging.critical(f"CRITICAL: Failed to initialize the LLM summarizer, which is required. Error: {e}")
        sys.exit(1)
        
    # --- Setup Directories ---
    os.makedirs(args.output_dir, exist_ok=True)
    downloads_dir = os.path.join(args.output_dir, "downloads")
    transcripts_dir = os.path.join(args.output_dir, "transcripts")
    summaries_dir = os.path.join(args.output_dir, "summaries")
    for d in [downloads_dir, transcripts_dir, summaries_dir]:
        os.makedirs(d, exist_ok=True)

    max_len = config.getint('General', 'max_filename_len')
    whisper_model = config.get('Whisper', 'model')

    # --- Processing Loop ---
    for url in urls_to_process:
        logging.info(f"--- Processing URL: {url} ---")
        
        # 1. Download Audio
        download_result = download_audio_library(url, downloads_dir, max_len, args.force)
        if download_result is None:
            logging.error(f"Task FAILED for URL '{url}': Could not process audio download.")
            continue
        audio_path, video_title = download_result
        
        # 2. Transcribe Audio
        transcript_path = transcribe_audio(audio_path, whisper_model, transcripts_dir, args.force)
        if transcript_path is None:
            logging.error(f"Task FAILED for URL '{url}': Could not transcribe audio.")
            continue
            
        # 3. Summarize Text
        # Create deterministic summary filename for checking
        sanitized_title = sanitize_filename(video_title, max_len)
        summary_path = os.path.join(summaries_dir, f"{sanitized_title}.txt")

        if os.path.exists(summary_path) and not args.force:
            logging.info(f"Summary file already exists, skipping summarization: {summary_path}")
            logging.info(f"Task COMPLETED for URL '{url}' (all files existed).")
            continue
        
        if args.force and os.path.exists(summary_path):
             logging.warning(f"--force specified. Overwriting existing summary: {summary_path}")

        try:
            with open(transcript_path, "r", encoding="utf-8") as f:
                transcript_text = f.read()
        except Exception as e:
            logging.error(f"Task FAILED for URL '{url}': Could not read transcript file. Error: {e}", exc_info=True)
            continue
            
        summary_text = llm_summarizer.summarize(transcript_text, title=video_title)
        if not summary_text:
            logging.error(f"Task FAILED for URL '{url}': LLM failed to generate a summary.")
            continue

        logging.debug(f"Generated Summary:\n{summary_text}")

        # 4. Save Summary
        try:
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write(summary_text)
            logging.info(f"Task SUCCEEDED for URL '{url}': Summary saved to {summary_path}")
        except Exception as e:
            logging.error(f"Task FAILED for URL '{url}': Could not save the summary file. Error: {e}", exc_info=True)
            
    logging.info("--- All tasks completed. ---")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"An unexpected critical error occurred: {e}", exc_info=True)
        sys.exit(1)