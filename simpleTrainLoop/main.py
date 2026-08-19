from simplegrad.Tensor import Tensor
from simplegrad.MLP import MLP, MSELoss
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import kagglehub
import pandas as pd



def main():
    path = kagglehub.dataset_download("camnugent/california-housing-prices")
    df = pd.read_csv(path+"/housing.csv")
    df = df.drop(columns=["ocean_proximity"])
    df = df.dropna()

    y_min = df["median_house_value"].min()
    y_max = df["median_house_value"].max()

    df = (df - df.min()) / df.max()

    y_np = df["median_house_value"].values.reshape(-1, 1)
    x_np = df.drop(columns=["median_house_value"]).values

    x_train, x_test, y_train, y_test = train_test_split(x_np, y_np, test_size=0.2, random_state=42)

    model = MLP(8, [16, 1])

    x_train_T = Tensor(x_train)
    y_train_T = Tensor(y_train)
    x_test_T = Tensor(x_test)
    y_test_T = Tensor(y_test)

    train_loss_list = []
    test_loss_list = []

    epochs = 100000
    lr = 0.5

    print("Training...")
    for epoch in range(epochs):
        pred_train = model.forward(x_train_T)
        loss_train = MSELoss(pred_train, y_train_T)

        loss_train.backward()
        model.gradDes(lr)

        pred_test = model.forward(x_test_T)
        loss_test = MSELoss(pred_test, y_test_T)

        train_loss_list.append(loss_train.data)
        test_loss_list.append(loss_test.data)

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3} | Train Loss: {loss_train.data:.5f} | Test Loss: {loss_test.data:.5f}")


    pred = model.forward(x_test_T)

    pred_prices = (pred.data * y_max) + y_min
    real_prices = (y_test * y_max) + y_min

    for i in range(5):
        print(f"House {i + 1} | Prediction: ${pred_prices[i][0]:,.2f} | Real: ${real_prices[i][0]:,.2f}")


    plt.plot(train_loss_list, label="Train Loss", color="blue")
    plt.plot(test_loss_list, label="Test Loss", color="red", linestyle="--")
    plt.title("Learning Curve")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Error")
    plt.legend()
    plt.show()





if __name__ == "__main__":
    main()
