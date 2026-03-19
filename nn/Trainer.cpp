#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include "Trainer.h"
#include "Activation.h"

namespace cobalt_715::nn{

Matrix Trainer::forward(const Matrix &x){
  const Matrix *out = &x;//前層の出力をポインタで管理している
  for(Layer &l:neural){
    if(out->cols() != l.z.cols()) l.z = Matrix(l.W.rows(),out->cols());//バッチサイズにより変わる部分なので分岐している

    Matrix::dot_Bt(l.W,out->T(),l.z);//l.z = l.W  * out

    //バイアスを足している
    //NNのバイアスは行で見て等しいという性質があるため専用関数にしている
    l.add_bias();

    l.activation();//活性化している
    out = &l.a;
  }

  return neural[neural.size() - 1].a;//最終層の活性化済み出力を返す
}

Matrix Trainer::backward(const Matrix &dout,const Matrix &input,bool compute_input_grad){
  const int size = neural.size();

  neural.back().delta_hadamard_add_db(dout);//要素積とdb更新を同時にしている
  Matrix::dot_Bt(neural.back().delta,neural[size - 2].a,neural.back().dW);//dW = delta * a転置
  neural.back().W.T_to(neural.back().Wt);//メモリ確保を抑えるためWの転置をWtに保存している

  //バッチサイズにより変わる部分なので分岐している
  if(neural.back().grad.cols() != neural.back().delta.cols() || neural.back().grad.rows() != neural.back().Wt.rows())
    neural.back().grad = Matrix(neural.back().Wt.rows(),neural.back().delta.cols());

  //バッチサイズにより変わる部分なので分岐している
  if(neural.back().delta.rows() != neural.back().delta_t.cols() || neural.back().delta.cols() != neural.back().delta_t.rows())
    neural.back().delta_t = Matrix(neural.back().delta.cols(),neural.back().delta.rows());

  neural.back().delta.T_to(neural.back().delta_t);//メモリ確保を抑えるため

  Matrix::dot_Bt(neural.back().Wt,neural.back().delta_t,neural.back().grad);//grad = W転置 * delta

  const Matrix *dou = &neural.back().grad;//勾配をポインタで管理している

  //以下基本は同じ
  for(int i = size - 2;i > 0;i--){
    neural[i].delta_hadamard_add_db(*dou);
    Matrix::dot_Bt(neural[i].delta,neural[i - 1].a,neural[i].dW);
    neural[i].W.T_to(neural[i].Wt);

    if(neural[i].grad.cols() != neural[i].delta.cols() || neural[i].grad.rows() != neural[i].Wt.rows())
      neural[i].grad = Matrix(neural[i].Wt.rows(),neural[i].delta.cols());

    if(neural[i].delta.rows() != neural[i].delta_t.cols() || neural[i].delta.cols() != neural[i].delta_t.rows())
      neural[i].delta_t = Matrix(neural[i].delta.cols(),neural[i].delta.rows());

    neural[i].delta.T_to(neural[i].delta_t);

    Matrix::dot_Bt(neural[i].Wt,neural[i].delta_t,neural[i].grad);

    dou = &neural[i].grad;
  }

  neural[0].delta_hadamard_add_db(*dou);
  Matrix::dot_Bt(neural[0].delta,input,neural[0].dW);

  //特殊なケースで最初の層からの勾配が欲しい時のための分岐
  if(compute_input_grad){
    neural[0].W.T_to(neural[0].Wt);

    if(neural[0].grad.cols() != neural[0].delta.cols() || neural[0].grad.rows() != neural[0].Wt.rows())
      neural[0].grad = Matrix(neural[0].Wt.rows(),neural[0].delta.cols());

    if(neural[0].delta.rows() != neural[0].delta_t.cols() || neural[0].delta.cols() != neural[0].delta_t.rows())
      neural[0].delta_t = Matrix(neural[0].delta.cols(),neural[0].delta.rows());

    neural[0].delta.T_to(neural[0].delta_t);

    Matrix::dot_Bt(neural[0].Wt,neural[0].delta_t,neural[0].grad);

    return neural[0].grad;
  }

  return Matrix(1,1);
}

//flattenつまり1列の行列の配列を受け取る
void Trainer::learn(const std::vector<Matrix> &inputs,const std::vector<Matrix> &targets,const int batch_size){
  learn_batch(make_batches(inputs,batch_size),make_batches(targets,batch_size));
}

//ミニバッチ化したMatrixの配列を受け取る
void Trainer::learn_batch(const std::vector<Matrix> &inputs,const std::vector<Matrix> &targets){
  const int input_rows = inputs.at(0).rows();
  const int target_rows = targets.at(0).rows();
  #ifndef NDEBUG
  if(inputs.size() != targets.size())
  throw std::invalid_argument(
    "learn_batch(): number of input samples and target samples must match. "
    "inputs.size()=" + std::to_string(inputs.size()) +
    ", targets.size()=" + std::to_string(targets.size())
  );

  for(int i = 0;i < inputs.size();i++){
    const Matrix &m = inputs.at(i);
    if(m.rows() != input_rows)
      throw std::invalid_argument(
        "learn_batch(): all input samples must have the same number of rows. "
        "Sample index: " + std::to_string(i) +
        ", expected rows: " + std::to_string(input_rows) +
        ", actual rows: " + std::to_string(m.rows())
      );
  }

  for(int i = 0;i < targets.size();i++){
    const Matrix &m = targets.at(i);
    if(m.rows() != target_rows)
      throw std::invalid_argument(
        "learn_batch(): all targets samples must have the same number of rows. "
        "Sample index: " + std::to_string(i) +
        ", expected rows: " + std::to_string(target_rows) +
        ", actual rows: " + std::to_string(m.rows())
      );
  }

  for(int i = 0;i < inputs.size();i++){
    const Matrix &input = inputs.at(i);
    const Matrix &target = targets.at(i);

    if(input.cols() != target.cols())
      throw std::invalid_argument(
        "learn_batch: input/target cols mismatch at index " + std::to_string(i)
      );
  }
  #endif

  for(int i = 0;i < inputs.size();i++){
    backward(forward(inputs[i]) - targets[i],inputs[i],false);
    step(targets[i].cols());
  }
}

//1列の行列を受け取る
std::vector<Matrix> Trainer::make_batches(const std::vector<Matrix> &matrixs,const int batch_size){
  const int matrixs_rows = matrixs.at(0).rows();
  #ifndef NDEBUG
  for(int i = 0;i < matrixs.size();i++){
    const Matrix &m = matrixs.at(i);
    if(m.rows() != matrixs_rows)
      throw std::invalid_argument(
        "learn(): all input samples must have the same number of rows. "
        "Sample index: " + std::to_string(i) +
        ", expected rows: " + std::to_string(matrixs_rows) +
        ", actual rows: " + std::to_string(m.rows())
      );
    if(m.cols() != 1)
      throw std::invalid_argument(
        "learn(): matrixs sample must be a column vector (n x 1). Sample index: " + std::to_string(i)
      );
  }
  #endif

  std::vector<Matrix> batch;

  const int batch_length = matrixs.size() / batch_size;
  const int batch_end = matrixs.size() % batch_size;

  for(int i = 0;i <= batch_length;i++){
    int size = batch_size;
    if(i == batch_length){
      if(batch_end == 0) break;
      size = batch_end;
    }

    Matrix batch_matrix(matrixs_rows,size);

    int col = 0;

    for(int j = i * batch_size;j < i * batch_size + size;j++){
      for(int row = 0;row < matrixs_rows;row++){
        batch_matrix(row,col) = matrixs.at(j).at(row,0);
      }
      col++;
    }

    batch.push_back(batch_matrix);
  }

  return batch;
}

void Trainer::loadModel(){
  neural.clear();
  std::ifstream load(modelPath);

  int n;
  int in;
  int out;
  int index = 0;
  std::string line;
  std::string s;
  std::string en;
  const Activation *activation = &activations::Sigmoid;

  while(std::getline(load,line)){
    if(line == "neural") break;
  }

  while(std::getline(load,line)){
    std::istringstream iss(line);
    iss >> s;
    if(s == "index"){iss >> index; continue;}
    if(s == "activation"){
      iss >> s;
      activation = &activations::getAct(s);
      continue;
    }
    if(s == "W"){en = "W"; continue;}
    if(s == "b"){en = "b"; continue;}
    if(s == "}") continue;
    if(s == "//" && en == "W"){
      iss >> in >> s >> out;
      neural.push_back(Layer(out,in));
      neural.at(index).act = activation;
    }
    //if(s == "//") continue;

    std::getline(load,line);
    if(en == "W"){
      for(int row = 0;row < neural.at(index).W.rows();row++){
        std::getline(load,line);
        std::istringstream iss2(line);
        for(int col = 0;col < neural.at(index).W.cols();col++){
          iss2 >> s >> neural.at(index).W.at(row,col);
        }
      }
    }else if(en =="b"){
      for(int row = 0;row < neural.at(index).b.rows();row++){
        std::getline(load,line);
        std::istringstream iss2(line);
        iss2 >> s >> neural.at(index).b.at(row,0);
      }
    }
  }
}

void Trainer::saveModel() const{
  std::ofstream save(modelPath);

  save << "neural\n";
  for(int i = 0;i < neural.size();i++){
    save << "\nindex " << i << "\n" << neural.at(i).to_string() << "\n";
  }
}

void Trainer::makeModel(const std::vector<int> &a,const std::vector<Activation> &acts) const{
  std::ofstream save(modelPath);
  save << "neural\n";
  for(int i = 0;i < a.size() - 1;i++){
    save << "\nindex " << i << "\n";

    Layer l(a.at(i),a.at(i + 1));
    l.act = &acts.at(i);

    l.W = Matrix(a.at(i + 1),a.at(i));
    l.b = Matrix(a.at(i + 1),1);

    double limit = sqrt(6.0 / (a.at(i + 1) + a.at(i)));
    for(int row = 0;row < l.W.rows();row++){
      for(int col = 0;col < l.W.cols();col++){
        l.W(row,col) = ((double)rand() / RAND_MAX * 2 - 1) * limit;
      }
    }

    /*for(int row = 0; row < l.W.rows(); row++){
      for(int col = 0; col < l.W.cols(); col++){
        double stddev = sqrt(1.0 / a.at(i)); // n_in
        l.W(row,col) = stddev * ((double)rand() / RAND_MAX * 2 - 1) * 2; // -stddev~+stddev
        //l.W(row,col) = std::abs(l.W(row,col));
      }
    }*/

    save << l.to_string() << "\n";

  }
}

}//namespace cobalt_715::nn