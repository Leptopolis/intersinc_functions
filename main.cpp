#include <immintrin.h>
#include <cmath>
#include <limits>
#include <fstream>
#include <vector>
#include <iostream>
#include <chrono>
enum ErrorStatus {
    SUCCESS = 0,
    ERROR_NULL_POINTER = 1,
    ERROR_ZERO_SIZE = 2,
    ERROR_EMPTY_ARRAY = 3,
    ERROR_FILE_READ = 4
};

int findMaxValueSSE(const float* arr, float& maxVal, int& maxIndex, int size) {
    auto start = std::chrono::steady_clock::now();
    if (arr == nullptr) return ERROR_NULL_POINTER;
    if (size <= 0) return ERROR_ZERO_SIZE;
    
    const float NEG_INF = -std::numeric_limits<float>::infinity();
    
    __m128 maxVec = _mm_set1_ps(NEG_INF);
    __m128i idxVec = _mm_setzero_si128();
    
    int i = 0;
    const int vectorSize = 4;
    const int vectorCount = size / vectorSize;
    
    for (i = 0; i < vectorCount * vectorSize; i += vectorSize) {
        __m128 dataVec = _mm_loadu_ps(&arr[i]);
        __m128 cmpMask = _mm_cmpgt_ps(dataVec, maxVec);
        
        maxVec = _mm_max_ps(maxVec, dataVec);
        
        __m128i currentIndices = _mm_add_epi32(
            _mm_set1_epi32(i),
            _mm_setr_epi32(0, 1, 2, 3)
        ); // i i+1 i+2 i +3
    
        idxVec = _mm_blendv_epi8(idxVec, currentIndices, _mm_castps_si128(cmpMask));
    }

    float maxValues[4];
    int idxValues[4];
    _mm_storeu_ps(maxValues, maxVec);
    _mm_storeu_si128((__m128i*)idxValues, idxVec);
    
    float globalMax = maxValues[0];
    int globalIdx = idxValues[0];
    for (int j = 1; j < 4; j++) {
        if (maxValues[j] > globalMax) {
            globalMax = maxValues[j];
            globalIdx = idxValues[j];
        }
    }
    
    for (; i < size; i++) {
        if (arr[i] > globalMax) {
            globalMax = arr[i];
            globalIdx = i;
        }
    }
    
    if (!std::isfinite(globalMax) && globalMax != NEG_INF) {
        return ERROR_EMPTY_ARRAY;
    }
    
    maxVal = globalMax;
    maxIndex = globalIdx;
    auto end = std::chrono::steady_clock::now();
    std::cout << std::chrono::duration<double, std::milli>(end - start).count() << "\n";
    return SUCCESS;
}

int find_massive(const float* arr, float& maxVal, int& maxIndex, int size){
    maxVal = arr[0];
    auto start = std::chrono::steady_clock::now();
    for(int i = 0;i < size;i++){
        if(arr[i] > maxVal){
            maxVal = arr[i];
            maxIndex = i;
        }
    }
    auto end = std::chrono::steady_clock::now();
    std::cout << std::chrono::duration<double, std::milli>(end - start).count() << "\n";
    return SUCCESS;
}

int readArrayFromFile(const std::string& filename, std::vector<float>& arr) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        return ERROR_FILE_READ;
    }
    
    int size;
    file >> size;
    
    if (size <= 0) {
        file.close();
        return ERROR_ZERO_SIZE;
    }
    
    arr.resize(size);
    for (int i = 0; i < size; i++) {
        file >> arr[i];
        if (file.fail()) {
            file.close();
            return ERROR_FILE_READ;
        }
    }
    
    file.close();
    return SUCCESS;
}

int main() {
    std::vector<float> arr;
    std::string filename = "input_2.txt";
    
    // Чтение из файла
    int status = readArrayFromFile(filename, arr);
    if (status != SUCCESS) {
        std::cerr << "Error reading file: " << status << std::endl;
        return status;
    }
    
    float maxVal;
    int maxIndex;
    
    // Вызов функции поиска максимума
    status = findMaxValueSSE(arr.data(), maxVal, maxIndex, arr.size());
    float maxValT;
    int maxIndexT;
    status = find_massive(arr.data(), maxValT, maxIndexT, arr.size());
    if (maxValT == maxVal && status == SUCCESS) {
        std::cout << "Maximum value: " << maxVal << std::endl;
        std::cout << "Index: " << maxIndex << std::endl;
    } else {
        std::cerr << "Error finding maximum: " << status << std::endl;
        return status;
    }
    
    return 0;
}
