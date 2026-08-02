FROM python:3.10.1-buster

## DO NOT EDIT these 3 lines.
RUN mkdir /challenge
COPY ./ /challenge
WORKDIR /challenge

## Install your dependencies here using apt install, etc.

## Include the following line if you have a requirements.txt file.
RUN pip install -r requirements.txt

## OSF-MIL fine-tune submission: binary-label threshold, chosen from the
## reward sweep plateau center (tools/sweep_ft_threshold.py, 2026-08-01).
## Only affects the reward metric / binary output; the age-conditioned AUROC
## that decides the ranking is threshold-independent.
ENV NARNIA_OSF_THRESHOLD=0.50