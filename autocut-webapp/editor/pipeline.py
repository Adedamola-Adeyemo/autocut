# Add B-roll inputs (supports both video clips & Ken Burns animated images)
            broll_tags = []
            for b_idx, b in enumerate(broll_clips):
                local_b = tmp / f"b_in_{b_idx}{Path(b['path']).suffix or '.mp4'}"
                if Path(b["path"]) != local_b:
                    shutil.copy2(b["path"], local_b)
                dur_b = b["end"] - b["start"]

                if b.get("media_type") == "image":
                    cmd_final.extend(["-i", local_b.name])
                    n_frames = max(1, int(round(dur_b * 30)))
                    fc_lines.append(
                        f"[{input_idx}:v]scale={tw*2}:{th*2}:force_original_aspect_ratio=increase,"
                        f"crop={tw*2}:{th*2},"
                        f"zoompan=z='min(zoom+0.0016,1.16)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                        f"d={n_frames}:s={tw}x{th}:fps=30,setsar=1,format=yuv420p,"
                        f"setpts=PTS-STARTPTS+{b['start']:.3f}/TB[b{b_idx}];"
                    )
                else:
                    cmd_final.extend(["-stream_loop", "-1", "-i", local_b.name])
                    fc_lines.append(
                        f"[{input_idx}:v]scale={tw}:{th}:force_original_aspect_ratio=increase,"
                        f"crop={tw}:{th},setsar=1,fps=30,format=yuv420p,"
                        f"trim=duration={dur_b:.3f},setpts=PTS-STARTPTS+{b['start']:.3f}/TB[b{b_idx}];"
                    )

                broll_tags.append((f"[b{b_idx}]", b["start"], b["end"]))
                input_idx += 1
