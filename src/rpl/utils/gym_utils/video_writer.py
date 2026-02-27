import os
import imageio
import numpy as np

class AsyncVectorEnvVideoWriter:
    def __init__(self, output_dir, fps=20):
        self.output_dir = output_dir
        self.fps = fps
        self.active_writers = {}  # Map from env_id to open writer
        self.temp_filenames = {}  # Map from env_id to temp file path

        os.makedirs(self.output_dir, exist_ok=True)

    def add_frame(self, env_id, frame):
        if frame is None or not isinstance(frame, np.ndarray):
            return

        if env_id not in self.active_writers:
            temp_filename = os.path.join(self.output_dir, f"temp_env{env_id:02d}.mp4")
            writer = imageio.get_writer(temp_filename, fps=self.fps, codec='libx264', format='ffmpeg')
            self.active_writers[env_id] = writer
            self.temp_filenames[env_id] = temp_filename

        self.active_writers[env_id].append_data(frame)

    def save_episode(self, env_id, episode_idx, outcome: str):
        writer = self.active_writers.get(env_id, None)
        temp_filename = self.temp_filenames.get(env_id, None)

        if writer is not None:
            writer.close()
            final_filename = os.path.join(self.output_dir, f"ep{episode_idx:04d}_{outcome}.mp4")
            if os.path.exists(temp_filename):
                os.rename(temp_filename, final_filename)
                print(f"[VideoWriter] Saved episode {episode_idx} to {final_filename}")
            else:
                print(f"[VideoWriter WARNING] Temp file missing for episode {episode_idx}")
            del self.active_writers[env_id]
            del self.temp_filenames[env_id]

    def discard_episode(self, env_id):
        writer = self.active_writers.get(env_id, None)
        temp_filename = self.temp_filenames.get(env_id, None)

        if writer is not None:
            writer.close()
            if temp_filename and os.path.exists(temp_filename):
                os.remove(temp_filename)
                # print(f"[VideoWriter] Discarded temp video for env {env_id}")
            else:
                print(f"[VideoWriter WARNING] Temp file not found to discard for env {env_id}")
            del self.active_writers[env_id]
            del self.temp_filenames[env_id]
