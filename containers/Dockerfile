# Supply the committed digest from containers/base-image.txt through the build helper.
ARG PIXI_BASE
FROM ${PIXI_BASE}
WORKDIR /app
ENV PIXI_CACHE_DIR=/tmp/pixi-cache
COPY pixi.toml pixi.lock ./
RUN pixi install --locked -e default \
    && pixi shell-hook -s bash -e default > /opt/bloodmnist-activate.sh \
    && rm -rf /tmp/pixi-cache
COPY . .
RUN mkdir -p /app/data/raw /app/results \
    && cp containers/entrypoint.sh /usr/local/bin/bloodmnist-entrypoint
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
RUN /bin/bash /usr/local/bin/bloodmnist-entrypoint python -m unittest discover -s tests -v
ENTRYPOINT ["/bin/bash", "/usr/local/bin/bloodmnist-entrypoint"]
CMD ["python", "--version"]
