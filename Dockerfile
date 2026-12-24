FROM vllm/vllm-openai:v0.35.0
COPY q38e /opt/engine/q38e
COPY examples /opt/engine/examples
WORKDIR /opt/engine
ENV Q38E_SO=/opt/q38e/libq38e.so
RUN python3 q38e/ops.py
ENTRYPOINT ["python3", "-m", "q38e.serve", "--host", "0.0.0.0"]
