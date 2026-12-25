import sys

from inference.predict import predict

# Usage: python -m inference.test_predict path/to/scan.mhd
output = predict(sys.argv[1])
print(output[:2])
