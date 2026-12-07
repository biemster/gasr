#ifndef CONCH_TFLITE_C_API_H
#define CONCH_TFLITE_C_API_H

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__has_include)
#if __has_include(<tensorflow/lite/c/c_api.h>)
#include <tensorflow/lite/c/c_api.h>
#define CONCH_HAVE_OFFICIAL_TFLITE_H 1
#endif
#endif

#ifndef CONCH_HAVE_OFFICIAL_TFLITE_H
#ifdef __cplusplus
extern "C" {
#endif

typedef struct TfLiteModel TfLiteModel;
typedef struct TfLiteInterpreterOptions TfLiteInterpreterOptions;
typedef struct TfLiteInterpreter TfLiteInterpreter;
typedef struct TfLiteTensor TfLiteTensor;
typedef struct TfLiteDelegate TfLiteDelegate;

typedef enum TfLiteStatus {
    kTfLiteOk = 0,
    kTfLiteError = 1,
    kTfLiteDelegateError = 2,
    kTfLiteApplicationError = 3
} TfLiteStatus;

typedef enum TfLiteType {
    kTfLiteNoType = 0,
    kTfLiteFloat32 = 1,
    kTfLiteInt32 = 2,
    kTfLiteUInt8 = 3,
    kTfLiteInt64 = 4,
    kTfLiteString = 5,
    kTfLiteBool = 6,
    kTfLiteInt16 = 7,
    kTfLiteComplex64 = 8,
    kTfLiteInt8 = 9,
    kTfLiteFloat16 = 10,
    kTfLiteFloat64 = 11
} TfLiteType;

extern TfLiteModel* TfLiteModelCreate(const void* model_data, size_t model_size);
extern TfLiteModel* TfLiteModelCreateFromFile(const char* model_path);
extern void TfLiteModelDelete(TfLiteModel* model);

extern TfLiteInterpreterOptions* TfLiteInterpreterOptionsCreate(void);
extern void TfLiteInterpreterOptionsDelete(TfLiteInterpreterOptions* options);
extern void TfLiteInterpreterOptionsSetNumThreads(TfLiteInterpreterOptions* options, int32_t num_threads);
extern void TfLiteInterpreterOptionsAddDelegate(TfLiteInterpreterOptions* options, TfLiteDelegate* delegate);
extern void TfLiteInterpreterOptionsSetErrorReporter(
    TfLiteInterpreterOptions* options,
    void (*reporter)(void* user_data, const char* format, va_list args),
    void* user_data);

extern TfLiteInterpreter* TfLiteInterpreterCreate(const TfLiteModel* model,
                                                  const TfLiteInterpreterOptions* optional_options);
extern void TfLiteInterpreterDelete(TfLiteInterpreter* interpreter);

extern int32_t TfLiteInterpreterGetInputTensorCount(const TfLiteInterpreter* interpreter);
extern TfLiteTensor* TfLiteInterpreterGetInputTensor(const TfLiteInterpreter* interpreter, int32_t input_index);
extern TfLiteStatus TfLiteInterpreterResizeInputTensor(TfLiteInterpreter* interpreter,
                                                      int32_t input_index,
                                                      const int* input_dims,
                                                      int32_t input_dims_size);
extern TfLiteStatus TfLiteInterpreterAllocateTensors(TfLiteInterpreter* interpreter);
extern TfLiteStatus TfLiteInterpreterInvoke(TfLiteInterpreter* interpreter);

extern int32_t TfLiteInterpreterGetOutputTensorCount(const TfLiteInterpreter* interpreter);
extern const TfLiteTensor* TfLiteInterpreterGetOutputTensor(const TfLiteInterpreter* interpreter,
                                                           int32_t output_index);

extern TfLiteType TfLiteTensorType(const TfLiteTensor* tensor);
extern int32_t TfLiteTensorNumDims(const TfLiteTensor* tensor);
extern int32_t TfLiteTensorDim(const TfLiteTensor* tensor, int32_t dim_index);
extern size_t TfLiteTensorByteSize(const TfLiteTensor* tensor);
extern void* TfLiteTensorData(const TfLiteTensor* tensor);
extern const char* TfLiteTensorName(const TfLiteTensor* tensor);

#ifdef __cplusplus
}
#endif
#endif

#endif
