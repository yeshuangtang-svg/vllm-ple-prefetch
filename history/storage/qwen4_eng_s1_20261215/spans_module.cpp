#include "fs_io_spans.h"
static PyMethodDef methods[]={{"read_spans_init",read_spans_init,METH_VARARGS,nullptr},{"batch_read_spans",batch_read_spans,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};
static PyModuleDef mod={PyModuleDef_HEAD_INIT,"eng_spans",nullptr,-1,methods};
PyMODINIT_FUNC PyInit_eng_spans(){return PyModule_Create(&mod);}
