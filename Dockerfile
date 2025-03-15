# referenced lecture slides for this code
FROM python:3.12

WORKDIR /app

COPY . .

RUN pip install -r requirements.txt

# queried chatGPT to figure out the below line
CMD ["bash"]

